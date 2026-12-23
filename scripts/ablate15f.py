"""Task 15F. Isolated instance-level switches, sequential execution and epoch recovery."""
import argparse
import json
import math
from dataclasses import replace
from time import perf_counter
from threading import Event
import signal

import torch
from torch.nn import functional as F

from scripts.production_monitor import MonitoredProduction, monitor, resources, now
from scripts.gradient_diagnostics15c import verify
from scripts.compare15e import check_locked
from src.learning.models.gd_tcn import GatedTemporalLayer
from src.learning.training.engine import LIMIT, STEPS, ROOT, sha
from src.learning.training.store import Store
from src.learning.training.staging import backward

OUT = ROOT/'artifacts/results/task15f'
SEEDS = (42,123,2026)
MODES = {'A1':'full','A3':'full','A8':'full','A9':'off','A10':'plain_mean'}


class Ordinary(GatedTemporalLayer):
    def forward(self, values, presence):
        values = values.masked_fill(~presence.unsqueeze(-1),0)
        padded = F.pad(values.permute(1,2,0),(self.left_padding,0))
        update = self.filter(padded).tanh().permute(2,0,1)
        return self.norm(values+self.dropout(update)).masked_fill(~presence.unsqueeze(-1),0)


def disable_exchange(module, args, kwargs):
    return args, dict(kwargs,bottom_up=False,top_down=False)


def configure(model, variant):
    if variant not in MODES:
        raise ValueError(variant)
    if variant=='A1':
        # All three sets are bias-free. Zero contributions preserve query attributes.
        model.encoder.spatial_temporal.spatial.edge_encoder.requires_grad_(False)
        found = set()
        for name, layer in model.named_modules():
            key = name.split('.')[-1]
            if key in {'edge_scores','edge_values','edge_projections'}:
                found.add(key)
                layer.requires_grad_(False)
                for proj in layer.values():
                    assert proj.bias is None
                    proj.weight.zero_()
        assert len(found)==3
    elif variant=='A3':
        layers = [m for m in model.modules() if isinstance(m,GatedTemporalLayer)]
        assert layers
        for layer in layers:
            del layer.gate
            layer.__class__ = Ordinary
    elif variant=='A8':
        model.encoder.hierarchy.requires_grad_(False)
        model.encoder.register_forward_pre_hook(disable_exchange,with_kwargs=True)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class Ablation(MonitoredProduction):
    def __init__(self, source, variant, seed):
        super().__init__(source,seed,1,OUT/variant/str(seed))
        self.count = configure(self.model,variant)
        self.loss.settings = replace(self.loss.settings,hierarchy_mode=MODES[variant])
        self.opt.param_groups[0]['params'] = [p for p in self.model.parameters() if p.requires_grad]
        self.signature += ('15F',variant,self.count,MODES[variant],sha(ROOT/'scripts/ablate15f.py'))


def pilot(source):
    records = {}
    for v in MODES:
        t = Ablation(source,v,42)
        torch.cuda.reset_peak_memory_stats()
        keys = t.schedule()[0]
        start = perf_counter()
        batch,_ = t.prepare_update(keys)
        torch.cuda.synchronize()
        ready = perf_counter()
        loss = backward(t,batch)
        torch.cuda.synchronize()
        seconds = perf_counter()-ready
        norm = torch.stack([p.grad.norm() for p in t.model.parameters() if p.grad is not None]).norm().item()
        assert math.isfinite(loss) and math.isfinite(norm) and norm>0 and t.step==0
        assert all(p.grad is None for p in t.model.parameters() if not p.requires_grad)
        row = dict(params=t.count,loss=loss,norm=norm,prepare_s=ready-start,compute_s=seconds,
                   settings=MODES[v],**resources())
        records[v] = row
        print(v,row,flush=True)
        del batch,t
    # Use historical validation time and an uncached four-graph probe for planning.
    seconds = sum(193*(r['compute_s']+r['prepare_s'])+634.821 for r in records.values())
    print('Planning hours at 28 and 50 epochs',seconds*84/3600,seconds*150/3600,flush=True)
    return records


def save(path,value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False))
    temp.replace(path)


def fit(source,v,s,stop,pilots):
    t = Ablation(source,v,s)
    assert t.count==pilots[v]['params']
    run = t.directory
    latest = run/'latest.pt'
    if latest.exists():
        t.resume(latest)
    else:
        run.mkdir(parents=True,exist_ok=False)
        t.save(latest)
    done = run/'complete.json'
    if done.exists():
        assert all(sha(run/(k+'.pt'))==h for k,h in json.loads(done.read_text())['pins'].items())
        return
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with monitor(run),(run/'progress.jsonl').open('a') as out:
        def log(row):
            print(json.dumps(dict(utc=now(),gpu=resources(),**row),allow_nan=False),file=out,flush=True)
            if 'validation' in row or ('loss' in row and row['step']%50==0):
                print(now(),v,s,t.step,t.validated,t.best,t.stale,flush=True)
        log(dict(start_step=t.step,params=t.count))
        t.execute(run,LIMIT-t.step,10,log,stop.is_set)
        if stop.is_set():
            return
        assert t.step==t.validated*STEPS and (t.stale==8 or t.validated==50)
        best = torch.load(run/'best.pt',map_location='cpu',weights_only=True)
        assert best['signature']==t.signature and best['best']==t.best and best['validated']==t.validated-t.stale
        save(done,dict(pins={k:sha(run/(k+'.pt')) for k in ('best','latest')},
             selected=best['validated'],score=t.best,epochs=t.validated,stale=t.stale,
             session_s=perf_counter()-start,**resources()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=['pilot','fit'])
    phase = parser.parse_args().phase
    assert torch.cuda.get_device_name()=='Quadro P5000' or 'Quadro P5000' in torch.cuda.get_device_name()
    OUT.mkdir(exist_ok=True,parents=True)
    record = dict(verified=verify(),locked=check_locked(),code=sha(ROOT/'scripts/ablate15f.py'))
    source = Store()
    path = OUT/'pilot.json'
    if phase=='pilot':
        assert not path.exists()
        save(path,dict(record=record,pilots=pilot(source)))
        return
    inputs = json.loads(path.read_text())
    assert inputs['record']==json.loads(json.dumps(record))
    stop = Event()
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *_: stop.set())
    source.prime(stop.is_set)
    for v in MODES:
        for s in SEEDS:
            if stop.is_set():
                return
            fit(source,v,s,stop,inputs['pilots'])
    assert verify()==record['verified']
    print('Training complete',flush=True)


if __name__=='__main__':
    assert __debug__
    main()
