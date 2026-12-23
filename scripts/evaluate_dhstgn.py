"""Task 15D. One chronological pass, shared immutable inputs, three independent selected states."""
import argparse
import json
from collections import Counter
from functools import lru_cache
from time import perf_counter as clock

import numpy as np
import polars as pl
import torch

from scripts.gradient_diagnostics15c import verify, FILES
from scripts.score15d import crps
from src.learning.training.inputs import ROOT,GRAPHS,DESIGN,Inputs,H,E
from src.learning.training.store import Store,guard,process_peak_rss
from src.learning.models.dhstgn import DHSTGN
from src.learning.models.delay_distributions import HurdleLogNormal
from src.learning.losses.supervision_alignment import align_observations,gather_cohorts
from src.learning.losses.hierarchical_consistency import select_distribution,aggregate_moments,consistency_terms

DEST = ROOT/'artifacts/results/task15d'
SELECT = [(42,20,13.619717025305498),(123,26,13.608276287359104),(2026,14,14.58353091322765)]


class EvaluationInputs(Inputs):
    """Scope the existing indexed query cache to one partition. Keep outcomes separate."""
    queries = Store.queries
    supervision = Store.supervision

    def __init__(self,split):
        super().__init__()
        self.allowed = {}
        self.limit = 0
        self.tables,self.offsets = {},{}
        for family,table in [(H,'graph_snapshot_index'),(E,'dynamic/event_cutoff_index')]:
            cutoffs = pl.scan_parquet(GRAPHS/(table+'.parquet')).filter(pl.col('split')==split).select('cutoff_minute').collect()
            assert cutoffs.height==cutoffs['cutoff_minute'].n_unique()
            self.allowed.update({(t,family):split for t in cutoffs['cutoff_minute']})
            q = self.loader._supervision(family+'_train_queries').filter(pl.col('split')==split).collect()
            self.tables[family] = q.sort('cutoff_minute',maintain_order=True).rechunk()
            self.offsets[family] = self.tables[family]['cutoff_minute'].to_numpy()
        ids = pl.concat([q.select('sample_id') for q in self.tables.values()])
        labels = pl.concat([self.loader._supervision(f+'_train_supervision') for f in (H,E)])
        self.targets = labels.join(ids.lazy(),on='sample_id',how='semi').sort('sample_id').collect().rechunk()
        self.ids = self.targets['sample_id'].to_numpy()
        assert len(self.ids)==ids.height and np.all(np.diff(self.ids)>0)
        self.loader.get_train_forecast_queries = self.queries
        self.loader.get_train_supervision = self.supervision
        self.loader.get_node_snapshot = lru_cache(1536)(self.loader.get_node_snapshot)
        self.loader._station_cache = lru_cache(640)(self.loader._station_at)
        self.issue.routes = self.issue.routes.collect().lazy()
        self.issue.intervals = self.issue.intervals.filter(pl.col('split')==split).collect().lazy()


def distribution(d):
    return HurdleLogNormal(*(x.cpu() for x in (d.zero_logit,d.mu,d.sigma)))


def scores(d,y,train):
    moments = d.latent_moments()
    ci = d.interval(reported=train)
    nll = -(d.reported_log_likelihood(y) if train else d.station_log_likelihood(y))
    values = dict(logit=d.zero_logit,mu=d.mu,sigma=d.sigma,mean=moments.mean,variance=moments.variance,
                  lower=ci.lower,median=ci.median,upper=ci.upper,nll=nll)
    assert nll.dtype==torch.float64 and all(t.isfinite().all() for t in values.values())
    return {k:v.numpy() for k,v in values.items()}


def station_table(issued,labels,view,arrival,station,aligned):
    a = aligned.station
    groups = labels.groups
    ix = a.prediction_rows
    station_ids = groups['station_target_index'].numpy()
    row_map = {int(s):i for i,s in enumerate(station_ids)}
    available = labels.station['target_available'].numpy()
    keep = np.flatnonzero((np.array(labels.station.metadata['view'])==view)&available)
    keep = keep[np.argsort(aligned.station_mapping[keep])]
    assert np.array_equal(aligned.station_mapping[keep],ix.numpy())
    gi = [row_map[i] for i in keep]
    size = groups['full_station_target_member_count'][gi].numpy()
    matched = groups['matched_unique_visit_count'][gi].numpy()
    cohorts = gather_cohorts(issued,labels,aligned,'cpu',view)
    index = {int(v):i for i,v in enumerate(ix)}
    positions = np.array([index[int(v)] for v in cohorts.station_rows],dtype=int)
    status = np.where(matched==0,'unmatched',np.where(matched<size,'partial','ineligible')).astype(object)
    status[positions] = 'complete'
    aggregate = aggregate_moments(select_distribution(arrival,cohorts.train_rows).latent_moments(),
                                  cohorts.group_indices,cohorts.counts,.1)
    terms = consistency_terms(select_distribution(station,cohorts.station_rows).latent_moments(),aggregate)
    cols = dict(view=np.full(len(ix),view),station=a.source_keys[:,0],hour=a.source_keys[:,1],
                horizon=issued.station['horizon_hours'][ix].numpy(),size=size,matched=matched,
                status=status.tolist(),y=a.targets.numpy(),**scores(select_distribution(station,ix),a.targets,False))
    for name,t in vars(terms).items():
        values = np.full(len(ix),np.nan)
        values[positions] = t.numpy()
        assert np.isfinite(values[positions]).all()
        cols[name] = values
    return pl.DataFrame(cols)


def train_table(issued,labels,aligned,arrival,prob,derived,valid):
    a = aligned.arrival
    i = a.prediction_rows
    train = issued.train
    targets = labels.train
    assert np.array_equal(aligned.train_mapping,np.arange(len(train)))
    dep = targets['departure_mask'][i]
    assert torch.equal(a.targets[dep],targets['departure_delay_minutes'][i][dep])
    assert torch.equal(targets['severe_mask'],targets['arrival_mask'])
    lead = np.asarray(train.metadata['scheduled_lead_minutes'],dtype=float)[i.numpy()]
    return pl.DataFrame(dict(sample=train['sample_id'][i].numpy(),run=train['run_index'][i].numpy(),
        visit=a.source_keys[:,0],station=train['target_station_index'][i].numpy(),
        horizon=train['station_step'][i].numpy(),lead=lead,y=a.targets.numpy(),departure=dep.numpy(),
        timing_valid=valid[i].numpy(),prob=prob[i].numpy(),derived=derived[i].numpy(),
        **scores(select_distribution(arrival,i),a.targets,True)))


def load_models(source):
    models = {}
    for (seed,epoch,score),file in zip(SELECT,FILES[::2],strict=True):
        state = torch.load(file,map_location='cpu',weights_only=True)
        assert state['validated']==epoch and state['step']==epoch*193 and state['signature'][1]==seed
        assert state['best']==score and state['stale']==0 and state['signature'][3]==sha_release()
        model = DHSTGN(source.adapter.contract,DESIGN)
        model.load_state_dict(state['model'],strict=True)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad)==2171943
        models[seed] = model.cuda().eval()
    return models


def sha_release():
    from src.learning.training.inputs import RELEASE
    return RELEASE


def flush(directory,buffers,n):
    for (seed,kind),frames in buffers.items():
        if frames:
            path = directory/f'{seed}_{kind}_{n:05d}.parquet'
            assert not path.exists()
            pl.concat(frames,how='vertical_relaxed').write_parquet(path,compression='zstd')
            frames.clear()


@torch.inference_mode()
def execute(split,directory):
    from collections import defaultdict
    torch.set_num_threads(4)
    torch.manual_seed(15042)
    start = clock()
    source = EvaluationInputs(split) if split=='test' else Inputs()
    models = load_models(source)
    keys = sorted(source.allowed,key=lambda k:(k[0],k[1]==E)) if split=='test' else [(11580,H),(13301,E)]
    print('Ready',split,len(keys),flush=True)
    buffers = defaultdict(list)
    reasons = Counter()
    sync = torch.cuda.synchronize
    sync()
    setup = clock()-start
    obs = []
    for n,(t,family) in enumerate(keys,1):
        guard()
        sync()
        t0 = clock()
        g = source.adapter.convert(source.loader.get_graph_snapshot(t,family))
        assert g.identity.split==split and source.allowed[t,family]==split
        history = source.history.prepare(g,restrict_runs=False)
        issued = source.issue.issue(g)
        t1 = clock()
        graph,h,i = g.to('cuda'),history.to('cuda'),issued.to('cuda')
        sync()
        t2 = clock()
        preds = {}
        for seed,model in models.items():
            sync()
            begin = clock()
            heads = model(graph,h,i).heads
            sync()
            seconds = clock()-begin
            arrival = distribution(heads.arrival)
            station = distribution(heads.station)
            assert heads.departure.distribution is heads.arrival and not heads.departure.additional_dwell.any()
            delay = heads.arrival.latent_moments().mean
            timing = heads.departure.candidate_timing(delay)
            valid = timing.etd_valid
            assert torch.equal(delay,timing.departure_delay)
            assert torch.allclose((timing.candidate_etd-timing.candidate_eta)[valid].double(),
                                  timing.actual_dwell[valid].double(),rtol=0,atol=1e-6)
            prob,derived = heads.severe.logit.double().sigmoid().cpu(),heads.severe.arrival_probability.cpu()
            assert all(x.isfinite().all() for x in [*vars(arrival).values(),*vars(station).values(),prob,derived])
            preds[seed] = arrival,station,prob,derived,valid.cpu()
            sync()
            finish = clock()
            obs.append(dict(seed=seed,cutoff=t,family=family,prep=t1-t0,transfer=t2-t1,model=seconds,
                output=finish-begin-seconds,end_to_end=t2-t0+finish-begin,train_nodes=g.graph['train_node'].num_nodes,
                edges=g.graph.num_edges,queries=len(issued.train),stations=len(issued.station),
                allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                rss=process_peak_rss()))
        horizons = sorted(set(issued.station['horizon_hours'].tolist()))
        labels = source.labels.retrieve(issued.train_queries,horizons=horizons,hierarchy=True)
        views = ['actual','scheduled'] if horizons else ['actual']
        aligned = {v:align_observations(issued,labels,'cpu',v) for v in views}
        reasons.update(family+'/'+str(y) for y in labels.train.metadata['supervision_outcome'])
        for seed,(a,s,p,d,v) in preds.items():
            def add(kind,frame):
                if frame.height:
                    buffers[seed,kind].append(frame.with_columns(pl.lit(t).alias('cutoff'),pl.lit(family).alias('family')))
            add('train',train_table(issued,labels,aligned['actual'],a,p,d,v))
            if horizons:
                for view in views:
                    add('station',station_table(issued,labels,view,a,s,aligned[view]))
        if split=='train':
            for frames in buffers.values():
                frame = frames[-1].head(32)
                z = crps(*(frame[k].to_numpy() for k in ['y','logit','mu','sigma']),'visit' in frame.columns)
                assert np.isfinite(z).all() and (z>=-1e-8).all()
        if n%100==0 or n==len(keys):
            flush(directory,buffers,n)
            print(n,t,round(clock()-start,2),flush=True)
    if split=='test':
        assert sum(x['queries'] for x in obs[::3])==len(source.ids)
    pl.DataFrame(obs).write_parquet(directory/'timing.parquet')
    info = dict(split=split,setup=setup,elapsed=clock()-start,graphs=len(keys),outcomes=reasons,
                gpu=torch.cuda.get_device_name(),peak_ram=process_peak_rss(),
                files={str(seed):p.stat().st_size for (seed,_,_),p in zip(SELECT,FILES[::2])})
    (directory/'run.json').write_text(json.dumps(info,indent=2))
    print(info)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('--split',choices=['train','test'],required=True)
    split = parser.parse_args().split
    if split=='test':
        assert json.loads((DEST/'train/run.json').read_text())['graphs']==2
    directory = DEST/split
    assert not directory.exists()
    before = verify()
    directory.mkdir(parents=True)
    (directory/'before.json').write_text(json.dumps(before,indent=2))
    try:
        execute(split,directory)
    finally:
        after = verify()
        (directory/'after.json').write_text(json.dumps(after,indent=2))
        assert before==after
