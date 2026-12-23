"""Read-only, single-snapshot A0 inference. Outcome retrieval is explicitly separate."""
from dataclasses import dataclass
import json
import math
from time import perf_counter

import polars as pl
import torch

from src.learning.training.inputs import Inputs, H, E, DESIGN, GRAPHS, ROOT, RELEASE
from src.learning.models.dhstgn import DHSTGN
from src.learning.models.query_representation import scheduled_edge_rows, SCHEDULED
from src.validation.release import sha

DIGEST = "a92300429e38b0ee9f1ff2e3146a685978fa2ce461afa5d49da127774b92dead"


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def sample_metrics(pairs):
    valid = [(p,y) for p,y in pairs if y is not None]
    if not valid:
        return None
    errors = [p['mean']-y for p,y in valid]
    return dict(n=len(valid), mae=math.fsum(map(abs,errors))/len(valid),
                rmse=math.sqrt(math.fsum(e*e for e in errors)/len(valid)),
                coverage=sum(p['lower']<=y<=p['upper'] for p,y in valid)/len(valid))


@dataclass
class Request:
    graph: object
    history: object
    issued: object
    train: list
    stations: list
    times: dict


@dataclass
class Prediction:
    request: Request
    train: list
    stations: list


class Demo:
    def __init__(self, device=None):
        torch.set_num_threads(4)
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        manifest = ROOT/'configs/learning_layer_release.json'
        check(sha(manifest)==DIGEST, 'Unexpected release manifest')
        release = json.loads(manifest.read_text(encoding='utf8'))
        self.pins = release['sha256']
        self.info = release['verification']
        check(self.info['dataset']['freeze_sha256']==RELEASE, 'Data release mismatch')
        for path,digest in self.pins.items():
            if path.startswith(('src/','configs/')) or path=='reports/learning/task15g_final_scientific_report.json':
                check(sha(ROOT/path)==digest, 'Changed release file '+path)
        self.choices = {r['seed']:r for r in self.info['production'] if r['role']=='validation-selected'}
        check(set(self.choices)=={42,123,2026} and min(self.choices,key=lambda s:
              self.choices[s]['best_validation_mae_min'])==123,'Validation ranking mismatch')
        self.source = Inputs()
        self.load(123)
        # Issuance metadata only. EvaluationInputs would eagerly load test outcomes.
        self.catalog = pl.concat([pl.scan_parquet(GRAPHS/f'supervision/{f}_train_queries.parquet')
            .filter(pl.col('split')=='test').select('train_number','candidate_run_id','family',
                'cutoff_minute','prediction_cutoff','station_step','target_station_code',
                'target_schedule_row','sample_id','update_index','run_index') for f in (H,E)]).collect()
        self.hours = (pl.scan_parquet(GRAPHS/'supervision/station_forecast_index.parquet')
            .filter(pl.col('split')=='test').select('cutoff_hour','prediction_cutoff','horizon_hours').collect())
        self.codes = dict(pl.read_parquet(GRAPHS/'static/station_nodes.parquet',
                                           columns=['station_code','station_index']).rows())
        self.by_id = {i:c for c,i in self.codes.items()}

    def load(self,seed):
        r = self.choices[seed]
        path = ROOT/r['path']
        check(sha(path)==r['sha256']==self.pins[r['path']], 'Checkpoint digest mismatch')
        state = torch.load(path,map_location='cpu',weights_only=True)
        check(state['signature'][1]==seed and state['signature'][3]==RELEASE
              and state['validated']==r['epoch'] and state['step']==193*r['epoch']
              and state['stale']==0 and state['best']==r['best_validation_mae_min'],'Wrong checkpoint state')
        model = DHSTGN(self.source.adapter.contract,DESIGN)
        model.load_state_dict(state['model'],strict=True)
        check(sum(p.numel() for p in model.parameters() if p.requires_grad)==2171943
              and set(dict(model.heads.named_children()))==set(self.info['heads'])
              and all(p.dtype==torch.float32 for p in model.parameters()),'Unexpected A0 structure')
        self.model = model.to(self.device).eval()
        self.selected = r

    def sync(self):
        if self.device.type=='cuda':
            torch.cuda.synchronize(self.device)

    def prepare(self,family,minute,run=None,code=None,joint=False):
        start = perf_counter()
        check(family in (H,E) and (run is not None or code in self.codes),'Invalid request')
        if run is not None:
            q = self.catalog.filter((pl.col('candidate_run_id')==run)&(pl.col('family')==family)
                                    &(pl.col('cutoff_minute')==minute)).sort('station_step')
            check(q.height>0 and q['update_index'].n_unique()==1,'No issued visits at this cutoff')
        if code or joint:
            check(family==H and minute%60==0 and minute//60 in self.hours['cutoff_hour'].to_list(),
                  'Station forecasts require an issued hourly cutoff')
        src = self.source
        g = src.adapter.convert(src.loader.get_graph_snapshot(minute,family))
        check(g.identity.split=='test' and g.identity.family==family and g.identity.cutoff_minute==minute,
              'Outside the held-out snapshot')
        graph_end = perf_counter()
        h = src.history.prepare(g,restrict_runs=False)
        history_end = perf_counter()
        i = src.issue.issue(g)
        rows, stations = [], []
        tr = i.train
        if run is not None:
            current = (pl.scan_parquet(GRAPHS/'dynamic/train_node_updates.parquet')
                .filter(pl.col('update_index')==q['update_index'][0]).collect().row(0,named=True))
            check(current['run_index']==q['run_index'][0] and current['state_start']<=minute<current['active_until'],
                  'Latest active update mismatch')
            idx = {key:n for n,key in enumerate(tr['sample_id'].tolist())}
            edge = scheduled_edge_rows(g.graph,tr)
            raw = g.graph[SCHEDULED].edge_attr
            for a in q.iter_rows(named=True):
                n = idx[a['sample_id']]
                check(tr.metadata['candidate_run_id'][n]==run and
                      all(int(tr[k][n])==a[k] for k in ['run_index','station_step','target_schedule_row'])
                      and int(tr['target_station_index'][n])==self.codes[a['target_station_code']],
                      'Scheduled occurrence mismatch')
                x = raw[edge[n]]
                t = i.timing
                ok = bool(t.arrival_anchor[n] and x[self.model.scheduled_valid_column])
                dep = bool(ok and t.departure_anchor[n] and not x[self.model.dwell_missing_column]
                           and t.terminal_known[n] and not t.terminal[n] and t.dwell[n]>=0
                           and t.departure[n]-t.arrival[n]==t.dwell[n])
                rows.append(dict(index=n,code=a['target_station_code'],sample=a['sample_id'],
                    step=a['station_step'],occurrence=a['target_schedule_row'],run=run,
                    last=self.by_id[current['station_index']],delay=current['latest_arrival_delay_minutes'],
                    arrival=float(t.arrival[n]) if ok else None,departure=float(t.departure[n]) if dep else None))
        codes = list(dict.fromkeys(r['code'] for r in rows)) if joint else ([code] if code else [])
        for c in codes:
            st = i.station
            ids = torch.where(st['station_index']==self.codes[c])[0].tolist()
            for n in ids:
                stations.append(dict(index=n,code=c,station=self.codes[c],hour=int(st['target_hour'][n]),
                                     step=int(st['horizon_hours'][n])))
        return Request(g,h,i,rows,stations,dict(graph=graph_end-start,history=history_end-graph_end,
                                                issuance=perf_counter()-history_end))

    @torch.inference_mode()
    def predict(self,r):
        self.sync()
        start = perf_counter()
        g,h,i = (obj.to(self.device) for obj in (r.graph,r.history,r.issued))
        self.sync()
        ready = perf_counter()
        heads = self.model(g,h,i).heads
        self.sync()
        end = perf_counter()
        check(heads.departure.distribution is heads.arrival and not heads.departure.additional_dwell.any(),
              'Unexpected dwell formulation')
        means = heads.arrival.latent_moments().mean
        timing = heads.departure.candidate_timing(means)
        direct = heads.severe.logit.double().sigmoid()
        derived = heads.severe.arrival_probability
        train,stations = [],[]
        for rows,target,dist,reported in [(r.train,train,heads.arrival,True),
                                           (r.stations,stations,heads.station,False)]:
            if not rows:
                continue
            ci = dist.interval(reported=reported)
            values = means if reported else dist.latent_moments().mean
            for item in rows:
                n = item['index']
                p = dict(item,mean=float(values[n]),lower=float(ci.lower[n]),upper=float(ci.upper[n]))
                if reported:
                    p.update(prob=float(direct[n]),derived=float(derived[n]),
                             departure_delay=float(timing.departure_delay[n]),
                             eta=float(timing.candidate_eta[n]) if timing.eta_valid[n] else None,
                             etd=float(timing.candidate_etd[n]) if timing.etd_valid[n] else None)
                    check(0<=p['prob']<=1 and 0<=p['derived']<=1,'Invalid probability')
                check(all(math.isfinite(v) for v in p.values() if isinstance(v,float))
                      and p['lower']<=p['upper'],'Invalid forecast')
                target.append(p)
        self.sync()
        r.times.update(transfer=ready-start,forward=end-ready,output=perf_counter()-end)
        r.times['total'] = sum(v for k,v in r.times.items() if k!='total')
        return Prediction(r,train,stations)

    def reveal(self,pred):
        check(isinstance(pred,Prediction),'Inference must precede validation')
        i = pred.request.issued
        horizons = sorted({a['step'] for a in pred.stations})
        y = self.source.labels.retrieve(i.train_queries,horizons=horizons,hierarchy=False)
        trains,stations = [],[]
        for p in pred.train:
            n = p['index']
            check(int(y.train['sample_id'][n])==p['sample'],'Wrong outcome')
            actual = float(y.train['arrival_delay_minutes'][n]) if y.train['arrival_mask'][n] else None
            if actual is not None:
                check(y.train['severe_mask'][n] and bool(y.train['severe_delay'][n])==(actual>=60),
                      'Severe outcome mismatch')
            trains.append((p,actual))
        if horizons:
            st = y.station
            lookup = {(int(st['station_index'][j]),int(st['horizon_hours'][j]),int(st['target_hour'][j])):
                      float(st['target_mean_minutes'][j]) for j in torch.where(st['target_available'])[0].tolist()
                      if st.metadata['view'][j]=='actual'}
            for p in pred.stations:
                stations.append((p,lookup.get((p['station'],p['step'],p['hour']))))
        return trains,stations
