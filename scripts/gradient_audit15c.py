"""Offline forensic audit. No model, optimizer or data loader is instantiated."""
import csv
import json
import math
import random
from datetime import datetime
from statistics import mean, stdev
from zipfile import ZipFile

import numpy as np
import torch

from scripts.validate_learning_environment import verify_frozen
from src.learning.training.inputs import ROOT, H, E, index
from src.learning.training.store import fingerprint
from src.validation.release import sha

BASE = ROOT/'reports/learning'
TERMS = 'arrival station independent_departure severe_classification hierarchy severe_probability_consistency'.split()
FIELDS = ['hourly','event','H1','H2','H3','score']
PINS = ['993bc25d8c2c28ca12fc21be9d55c4b08e630915956125e0c3fd009034273e70',
'b5a5a4dee66694fe5b7156325002f4458d47da7b9229c23e57573c04cc5cf454',
'39148029a4859ffc05a4fbf1c6813c2b7510f34bcda98f34c78c22c18532529b',
'c312a96cecfbbaf64db4da7334c37b460467a9469a85b24f45d47cd5b722ed21',
'813784f75c11dedd0525a0a3c30d7fdd8ce5835e180052d81901a97633c77673',
'20f87b4798a7bd7605ac10ff453f005a4bdafd82a49ec49bb7ea35dc86bae383']


def close(a,b):
    assert math.isfinite(a) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),(a,b)


def dist(x):
    return dict(zip(['min','p25','median','p75','p95','p99','max','mean','sd'],
                    [*np.percentile(x,[0,25,50,75,95,99,100]),mean(x),stdev(x)]))


def corr(a,b):
    return float(np.corrcoef(a,b)[0,1])


def stats(u):
    pre = [x['norm'] for x in u]
    return dict(pre=dist(pre),post=dist([x['clipped'] for x in u]),
                above={i:sum(n>i for n in pre) for i in (1,10,50,100,1000)})


def read_checkpoint(path, pin, row, seed, saves, signature):
    save = next(s for s in reversed(saves) if s['file']==path.name)
    assert sha(path)==pin==save['sha256'] and path.stat().st_size==save['size']
    with ZipFile(path) as z:
        assert z.testzip() is None
    state = torch.load(path,weights_only=True,map_location='cpu')
    assert json.loads(json.dumps(state['signature']))==signature and state['signature'][1]==seed
    for key,k in [('step','step'),('validated','epoch'),('stale','stale'),('best','best_score')]:
        assert state[key]==row[k]
    assert state['scheduler']==(row['step'],row['lr_end'])
    weights = state['model']
    assert sum(v.numel() for v in weights.values())==2171943
    layers = {}
    for k,v in weights.items():
        assert torch.isfinite(v).all()
        layers[k] = [float(v.double().norm()),float(v.abs().max())]
    opt = state['optimizer']['state']
    assert opt and all(torch.isfinite(t).all() for s in opt.values() for t in s.values() if torch.is_tensor(t))
    return dict(sha256=pin,step=state['step'],l2=math.sqrt(sum(x*x for x,y in layers.values())),
                max_abs=max(y for x,y in layers.values()),tensor_l2_max=layers,
                max_tensor=max(layers,key=lambda k:layers[k][1])),weights


def audit(seed,prefix,pins):
    d = ROOT/f'artifacts/checkpoints/production/seed{seed}'
    old = json.loads((BASE/f'{prefix}_measurements.json').read_text())
    csvrows = list(csv.DictReader((BASE/f'{prefix}_epochs.csv').read_text().splitlines()))
    for name,h in old['log_hashes'].items():
        assert sha(d/name)==h
    logs,saves,gpu = [[json.loads(x) for x in (d/f'{name}.jsonl').read_text().splitlines()]
                      for name in ('progress','checkpoints','gpu')]
    assert not any('error' in r for r in logs+gpu)
    starts = [r for r in logs if 'arguments' in r]
    assert [r['start_step'] for r in starts]==([0,193] if seed==42 else [0])
    assert all(r['signature']==starts[0]['signature'] and r['signature'][-2][0]==fingerprint()
               and r['arguments']['seed']==seed and r['arguments']['batch_size']==1 for r in starts)
    hours,events = [index(f,'train')['cutoff_minute'].to_list() for f in (H,E)]
    assert len(hours)==386 and len(events)==23160
    random.Random(f'{seed}:event:0').shuffle(events)
    samples = [(datetime.fromisoformat(r['utc']),r) for r in gpu]
    all_u,epochs,u = [],[],[]
    best,stale = math.inf,0
    for r in logs:
        if 'begin_updates' in r:
            start = datetime.fromisoformat(r['utc'])
        if 'terms' in r:
            u.append(r)
        if 'validation' not in r:
            continue
        n = len(epochs)+1
        assert stale<8 and n<=50 and len(u)==193
        h = hours.copy()
        random.Random(f'{seed}:hour:{n}').shuffle(h)
        keys = [key for a,b in zip(h,events[386*(n-1):386*n],strict=True) for key in ([a,H],[b,E])]
        w = min(5,max(n-3,0))*.02
        for j,x in enumerate(u):
            i = len(all_u)+1
            assert x['step']==i and x['epoch']==n and x['keys']==keys[4*j:4*j+4]
            lr = .0003*i/386 if i<=386 else .00003+.000135*(1+math.cos(math.pi*(i-386)/9264))
            close(lr,x['lr'])
            assert set(x['terms'])==set(TERMS) and x['terms']['independent_departure']==0
            for k,c in zip(TERMS,[1,1,0,.5,w,.05]):
                close(x['coefficients'][k],c)
                assert math.isfinite(x['terms'][k])
            close(x['loss'],sum(x['terms'][k]*x['coefficients'][k] for k in TERMS))
            g = x['norm']
            assert math.isfinite(g) and g>=0 and abs(x['clipped']-g*min(1,1/(g+1e-6)))<1e-5
            all_u.append(x)
        v = r['validation']
        assert not v['partial'] and v['graphs']==3294 and r['step']==193*n
        assert v['visits']=={H:41181,E:47109} and v['issues']=={H:82099,E:128136}
        assert v['station_counts']=={'1':37321,'2':37318,'3':37298}
        a,b = v['visit'][H],v['visit'][E]
        stations = [v['station'][str(k)] for k in (1,2,3)]
        score = (a+b)/4+sum(stations)/6
        close(score,v['score'])
        if score<best:
            best,pick,stale = score,n,0
        else:
            stale += 1
        end = datetime.fromisoformat(r['utc'])
        train = (datetime.fromisoformat(u[-1]['utc'])-start).total_seconds()
        readings = [x for t,x in samples if start<=t<end]
        summary = stats(u)
        row = dict(epoch=n,step=n*193,best_epoch=pick,best_score=best,stale=stale,
                   **dict(zip(FIELDS,[a,b,*stations,score])),hourly_issue=v['issue'][H],event_issue=v['issue'][E],
                   train_s=train,validation_s=v['seconds'],epoch_s=(end-start).total_seconds(),graphs_s=772/train,
                   lr_start=u[0]['lr'],lr_end=u[-1]['lr'],hierarchy_weight=w,
                   **{k:mean(x['terms'][k] for x in u) for k in TERMS},loss=mean(x['loss'] for x in u),
                   norm=summary['pre']['mean'],max_norm=summary['pre']['max'],clipped=summary['post']['mean'],
                   clip_count=summary['above'][1],gpu_util=mean(x['util'] for x in readings),
                   max_temp=max(x['temp'] for x in readings))
        assert row.keys()==old['epochs'][n-1].keys()==csvrows[n-1].keys()
        for k,y in row.items():
            close(y,old['epochs'][n-1][k])
            close(y,float(csvrows[n-1][k]))
        epochs.append(dict(**row,**summary))
        start,u = end,[]
    assert not u and len(epochs)==len(csvrows)==len(old['epochs'])==logs[-1]['validated']
    assert logs[-1]['final_step']==len(all_u) and stale==logs[-1]['stale']==8
    assert pick==old['selected'] and best==old['best']
    assert set(range(10,len(all_u)+1,10))<={s['step'] for s in saves if s['file']=='latest.pt'}
    assert [s['validated'] for s in saves if s['file']=='best.pt']==[x['epoch'] for x in epochs if x['best_epoch']==x['epoch']]
    paired = [read_checkpoint(d/file,pin,row,seed,saves,starts[0]['signature'])
              for file,pin,row in zip(['best.pt','latest.pt'],pins,[epochs[pick-1],epochs[-1]])]
    delta = {k:float((v.double()-paired[1][1][k]).norm()) for k,v in paired[0][1].items()}
    g = np.array([x['norm'] for x in all_u])
    def center(y):
        z = np.reshape(y,(-1,193))
        return (z-z.mean(axis=1,keepdims=True)).ravel()
    comparisons = {}
    for k in ['loss',*TERMS]:
        if k=='independent_departure':
            continue
        y = np.array([x[k] if k=='loss' else x['terms'][k] for x in all_u])
        comparisons[k] = dict(pooled=corr(g,y),within_epoch=corr(center(g),center(y)),
                              epoch_means=corr([x['norm'] for x in epochs],[x[k] for x in epochs]),
                              max_norm_percentile=100*float(np.mean(y<=y[g.argmax()])))
    peak = int(g.argmax())
    return dict(seed=seed,epochs=epochs,selected=epochs[pick-1],updates=len(g),**stats(all_u),
                correlations=comparisons,peak_window=all_u[peak-2:peak+3],
                first_above={t:next((x['step'] for x in all_u if x['norm']>t),None) for t in (20,50,100,1000)},
                blocks=[dict(start=i+1,end=i+32,median=float(np.median(g[i:i+32]))) for i in range(0,len(g)-31,32)],
                best=paired[0][0],latest=paired[1][0],tensor_delta_l2=delta,log_hashes=old['log_hashes'])


def add_moments(r):
    def moments(name):
        s=torch.load(ROOT.joinpath('artifacts/checkpoints/production')/f"seed{r['seed']}"/(name+'.pt'),map_location='cpu',weights_only=True)
        group,=s['optimizer']['param_groups']
        assert group['betas'][1]==.999
        m={}
        for (key,w),i in zip(s['model'].items(),group['params'],strict=True):
            t=s['optimizer']['state'].get(i)
            if t is None:
                m[key]=0.
                continue
            assert w.shape==t['exp_avg_sq'].shape and t['step'].item()==s['step']
            m[key]=float(t['exp_avg_sq'].double().sum())
        return m
    a,b=moments('best'),moments('latest')
    c={k:b[k]-.999**1544*a[k] for k in a}
    for name,m in [('best',a),('latest',b),('after_selection',c)]:
        total=sum(m.values())
        f={k:v/total for k,v in m.items()}
        r.setdefault('second_moments',{})[name]=dict(sum=total,share=f)
    for name,lo,hi in [('best',0,r['selected']['step']),('latest',0,r['updates']),
                       ('after_selection',r['selected']['step'],r['updates'])]:
        trace = 0.
        d = ROOT/f"artifacts/checkpoints/production/seed{r['seed']}/progress.jsonl"
        for line in d.open():
            x = json.loads(line)
            if 'terms' in x and lo<x['step']<=hi:
                trace = .999*trace+.001*x['clipped']**2
        observed = r['second_moments'][name]
        observed['reconstructed'] = trace
        assert abs(trace-observed['sum'])<.0001


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    torch.set_num_threads(4)
    release = verify_frozen()
    assert release['freeze_sha256']=='309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27'
    assert fingerprint()=='b088769ec9f9143ce3b756d53b4343d69d4201b31f9d85b9d46cf56d051d9a65'
    runs = [audit(s,p,PINS[2*i:2*i+2]) for i,(s,p) in enumerate(
        [(42,'task15b'),(123,'task15c_seed123'),(2026,'task15c_seed2026')])]
    accepted = json.loads((BASE/'task15c_summary.json').read_text())
    stats_all = {}
    for k in FIELDS:
        y = [r['selected'][k] for r in runs]
        stats_all[k] = dict(mean=mean(y),sample_sd=stdev(y))
        for f,x in stats_all[k].items():
            close(x,accepted['statistics'][k][f])
    result = dict(release=release,fingerprint=fingerprint(),runs=runs,statistics=stats_all,
                  checks='PASS',scope='Recorded aggregates and CPU tensor inspection only. No inference or updates.')
    for r in runs:
        add_moments(r)
    result['interpretation'] = dict(onset='Seed 2026 epoch 9, descriptive',cause='unresolved',
        signal='Post-clip second moments concentrate in input projections. No per-term gradients.',
        decision='Hold Task 15D for diagnostic review')
    payload = json.dumps(result,allow_nan=False,indent=2)
    with (BASE/'task15c_gradient_stability_audit.json').open('w',encoding='utf8') as out:
        out.write(payload)
    print(stats_all)
