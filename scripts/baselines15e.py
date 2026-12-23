"""Task 15E adapted point baselines. No modifications to DH-STGN or its feature store."""
import math
from collections import defaultdict
from functools import lru_cache
import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv
from src.graph_construction.dynamic_graph import INTERACTION
from src.learning.training.inputs import ROOT,GRAPHS,H,E,index,GraphLoader
from src.learning.models.shgt import segment_softmax

OUT = ROOT/'artifacts/results/task15e'
MODELS = ('RSTGCN','GAT-LSTM-GRU-MoE')
SEEDS = (42,123,2026)


def normalized(x,fit):
    center = np.nanmean(x[fit],0)
    scale = np.nanstd(x[fit],0)
    assert np.isfinite(center).all()
    return np.column_stack([np.nan_to_num((x-center)/np.where(scale>1e-7,scale,1)),np.isnan(x)]).astype('f')


def station_rows(loader,split):
    targets = loader._feature('station_prediction_targets').filter((pl.col('split')==split)&pl.col('target_available'))
    intervals = loader._supervision('station_forecast_index').filter(pl.col('split')==split)
    return intervals.join(targets,on=['target_hour','split']).join(loader.stations.lazy(),on='station_code').select(
        (pl.col('cutoff_hour').cast(pl.Int64)*60).alias('cutoff'),pl.col('station_index').alias('station'),
        pl.col('target_hour').alias('hour'),pl.col('horizon_hours').alias('horizon'),
        pl.col('target_mean_minutes').cast(pl.Float32).alias('y')).sort('cutoff','horizon','station').collect()


def train_rows(loader,split,f):
    q = loader._supervision(f+'_train_queries').filter(pl.col('split')==split)
    y = loader._supervision(f+'_train_supervision')
    a = q.join(y,on='sample_id').select(pl.col('sample_id').alias('sample'),pl.col('cutoff_minute').alias('cutoff'),
        pl.col('run_index').alias('run'),pl.col('service_index').alias('service'),pl.col('update_index').alias('update'),
        pl.col('target_station_index').alias('station'),pl.col('station_step').alias('horizon'),
        pl.col('scheduled_lead_minutes').alias('lead'),pl.col('source_row_number').alias('visit'),
        pl.col('arrival_delay_minutes').alias('y'),'target_available').sort('cutoff','sample').collect()
    assert a.height==a['sample'].n_unique()==q.select(pl.len()).collect().item()
    return a


class Station:
    def __init__(self,loader):
        self.loader = loader
        n = self.n = loader.stations.height
        b = loader._feature('baseline_station_features').collect().join(loader.stations,on='station_code')
        cols = ['hourly_'+m+'_'+k+'_delay_minutes' for k in ('arrival','departure') for m in ('mean','total')]
        a = b.select(*cols,'template_headway_minutes').to_numpy()/60
        i,j = b['history_hour'].to_numpy(),b['station_index'].to_numpy()
        assert len(np.unique(i.astype('int64')*n+j))==len(i)
        matrix = np.zeros((720,n,10),dtype='f')
        matrix[:,:,5:] = 1
        matrix[i,j] = normalized(a,(b['split']=='train').fill_null(False).to_numpy())
        self.x = torch.from_numpy(matrix).cuda()
        edges = loader._read('static/station_edges.parquet')
        self.edges = torch.tensor(edges.select('source_index','destination_index').to_numpy().T,dtype=torch.long,device='cuda')
        km = edges['usable_distance_km'].to_numpy()
        counts = edges['ntrains'].to_numpy()
        m = counts/counts.max()/np.where(km>0,km,np.inf)
        self.m = torch.tensor(m,dtype=torch.float,device='cuda')
        self.tables = {}
        self.samples = {}

    def prepare(self,split):
        a = station_rows(self.loader,split)
        self.tables[split,H] = a
        cut = a['cutoff'].to_numpy()
        weight = 1/a.select(pl.len().over('station','hour')).to_series().to_numpy()
        weight = weight/weight.sum()*len(np.unique(cut))
        for t in np.unique(cut):
            lo,hi = np.searchsorted(cut,[t,t+1])
            b = a.slice(int(lo),int(hi-lo))
            idx = b['station'].to_numpy().astype('int64')*3+b['horizon'].to_numpy()-1
            self.samples[int(t),H] = (torch.tensor(idx,device='cuda'),torch.tensor(b['y'].to_numpy(),device='cuda')/60,
                                     torch.tensor(weight[lo:hi],device='cuda',dtype=torch.float))
        return [(int(t),H) for t in np.unique(cut)]

    def sample(self,key):
        h = key[0]//60
        assert h>=168
        return ((self.x[[h-3,h-2,h-1,h-24,h-168]],self.edges,self.m),*self.samples[key])


class RailBranch(nn.Module):
    def __init__(self,t):
        super().__init__()
        self.time_q,self.time_k = nn.Linear(10,16),nn.Linear(10,16)
        self.space_q,self.space_k = nn.Linear(t*10,16),nn.Linear(t*10,16)
        self.cheb = nn.Linear(30,64)
        self.cnn = nn.Conv2d(64,64,(1,3),padding=(0,1))
        self.out = nn.Linear(64*t,3)
        nn.init.constant_(self.out.bias,.25)

    def forward(self,x,edge,prior):
        n = x.size(0)
        att = (self.time_q(x)@self.time_k(x).transpose(1,2)/4).softmax(-1)
        a = att@x
        src,dst = edge
        flat = a.flatten(1)
        score = (self.space_q(flat)[dst]*self.space_k(flat)[src]).sum(-1)*prior/4
        alpha,_ = segment_softmax(score[:,None],dst,n,torch.ones_like(score,dtype=torch.bool))
        def propagate(v):
            return torch.zeros_like(v).index_add_(0,dst,v[src]*alpha.unsqueeze(-1))
        t1 = -propagate(a)
        t2 = -2*propagate(t1)-a
        z = F.relu(self.cheb(torch.cat([a,t1,t2],-1)))
        z = F.relu(self.cnn(z.permute(2,0,1).unsqueeze(0)))
        return self.out(z.squeeze(0).permute(1,2,0).flatten(1))


class RSTGCN(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.parts = nn.ModuleList(RailBranch(t) for t in (3,1,1))
        self.fuse = nn.Parameter(torch.full((3,n,3),1/3))

    def forward(self,x,edge,prior):
        parts = [b(v.transpose(0,1),edge,prior) for b,v in zip(self.parts,x.split([3,1,1]))]
        return F.relu((self.fuse*torch.stack(parts)).sum(0)).flatten()


class Trains:
    def __init__(self,loader):
        self.loader = loader
        u = loader.index.updates
        ids = u['run_index']
        assert np.array_equal(u['update_index'],np.arange(len(ids)))
        fields = ['latest_arrival_delay_minutes','route_position','scheduled_progress_ratio',
            'remaining_scheduled_distance_km','remaining_scheduled_stops','scheduled_dwell_minutes',
            'scheduled_running_minutes','run_latest_delay_change_minutes','run_mean_delay_change_minutes']
        x = np.column_stack([u[k] for k in fields]).astype(float)
        start = u['state_start']
        fit = (start>=10080)&(start<33240)
        # Restrict normalization to update IDs belonging to training queries.
        qids = pl.concat([loader._supervision(f+'_train_queries').filter(pl.col('split')=='train').select('update_index')
                          for f in (H,E)]).unique().collect()['update_index'].to_numpy()
        fit &= np.isin(u['update_index'],qids)
        x = normalized(x,fit)
        order = np.lexsort((u['update_index'],start,ids))
        pos = np.argsort(order)
        back = order[np.maximum(pos[:,None]-np.arange(7,-1,-1),0)]
        valid = (ids[back]==ids[:,None])&(pos[:,None]>=np.arange(7,-1,-1))
        assert (start[back][valid]<=np.broadcast_to(start[:,None],valid.shape)[valid]).all()
        self.hist = torch.tensor(np.where(valid,back,len(x)),device='cuda')
        self.x = torch.tensor(np.vstack([x,np.zeros((1,x.shape[1]),dtype='f')]),device='cuda')
        self.features = x.shape[1]
        self.n = loader.stations.height
        self.tables,self.arrays,self.keys = {},{},{}
        self.spans = {}

    def prepare(self,split):
        keys = []
        for f in (H,E):
            a = train_rows(self.loader,split,f)
            self.tables[split,f] = a.filter('target_available')
            b = self.tables[split,f]
            table = 'graph_snapshot_index.parquet' if f==H else 'dynamic/event_cutoff_index.parquet'
            times = (index(f,split)['cutoff_minute'].to_list() if split!='test' else
                     pl.scan_parquet(GRAPHS/table).filter(pl.col('split')==split).select(
                     'cutoff_minute').sort('cutoff_minute').collect()['cutoff_minute'].to_list())
            assert set(a['cutoff'].unique())<=set(times)
            weight = 1/b.select(pl.len().over('visit')).to_series().to_numpy()
            w = np.zeros(len(a),dtype='f')
            mask = a['target_available'].to_numpy()
            w[mask] = weight/weight.sum()*len(times)
            self.arrays[split,f] = {k:a[k].to_numpy() for k in a.columns}
            self.arrays[split,f]['weight'] = w
            cut = a['cutoff'].to_numpy()
            limits = np.searchsorted(cut,np.asarray(times)[:,None]+np.array([0,1]))
            for t,(lo,hi) in zip(times,limits,strict=True):
                self.spans[t,f] = split,slice(lo,hi)
                keys.append((t,f))
        return sorted(keys)

    @lru_cache(maxsize=36000)
    def packed(self,key):
        t,f = key
        split,span = self.spans[key]
        q = self.arrays[split,f]
        fields,relations,_ = self.loader.index.view(t)
        rows = fields['update_index'].astype('int32')
        runs = fields['run_index']
        local = np.searchsorted(runs,q['run'][span])
        assert np.array_equal(rows[local],q['update'][span]) and (fields['state_start']<=t).all()
        lead = q['lead'][span].astype(float)
        age = fields['observation_age_minutes']
        context = np.column_stack((age/60,np.log1p(age))).astype('f')
        target = np.column_stack([local,q['station'][span],q['horizon'][span]-1]).astype('int32')
        info = np.column_stack([np.nan_to_num(lead/60),np.isnan(lead)]).astype('f')
        keep = q['target_available'][span]
        y = np.column_stack([q['y'][span][keep]/60,q['weight'][span][keep]]).astype('f')
        return rows,relations[INTERACTION].index.astype('int32'),context,target,info,np.flatnonzero(keep),y

    def sample(self,key):
        rows,edges,age,query,lead,idx,y = [torch.as_tensor(v,device='cuda') for v in self.packed(key)]
        return (self.x[self.hist[rows.long()]],edges.long(),age,query.long(),lead),idx,y[:,0],y[:,1]


class Mixture(nn.Module):
    def __init__(self,n,features):
        super().__init__()
        self.gat = GATConv(features+2,32,heads=4)
        self.past = nn.Linear(features,128)
        self.lstm = nn.LSTM(128,128,batch_first=True)
        self.step = nn.Embedding(3,16)
        self.gru = nn.GRU(16,128,batch_first=True)
        self.station = nn.Embedding(n,16)
        self.gate = nn.Linear(146,4)
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(146,64),nn.ReLU(),nn.Linear(64,1)) for _ in range(4))

    def forward(self,x,edge,age,query,lead):
        cur = F.elu(self.gat(torch.cat([x[:,-1],age],1),edge))
        seq = torch.cat([self.past(x[:,:-1]),cur[:,None]],1)
        _,(hidden,_) = self.lstm(seq)
        z,_ = self.gru(self.step.weight.expand(len(x),-1,-1).contiguous(),hidden)
        run,station,step = query.T
        h = torch.cat([z[run,step],self.station(station),lead],1)
        return (self.gate(h).softmax(1)*torch.cat([F.softplus(e(h)) for e in self.experts],1)).sum(1)
