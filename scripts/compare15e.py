"""Task 15E paired reductions with the locked 15D point metrics."""
import json
from itertools import combinations
import time
import numpy as np
import pandas as pd
from scripts.baselines15e import OUT,ROOT,SEEDS,MODELS,H,E
from scripts.score15d import weights,point
from src.validation.release import sha

REPORT = ROOT/'reports/learning'
LOCK = ROOT/'artifacts/results/task15d/test'
STAT = ['Historical Mean','Persistence']
DH = 'DH-STGN'
KEYS = ['mae','rmse','mape_pct']


def improve(base,dh):
    return 100*(base-dh)/base if base>0 else None


def check_locked():
    table = pd.read_csv(REPORT/'task15d_inventory.csv')
    for item in table.itertuples():
        if item.path in ['PROJECT_CONTEXT.md','PROGRESS.md','DEVELOPMENT_PLAN.md']:
            continue
        assert sha(ROOT/item.path)==item.sha256,item.path
    return len(table)-3


def joined(f):
    station = f=='station'
    keys = ['station','hour','horizon'] if station else ['sample']
    model = MODELS[int(not station)]
    a = pd.read_parquet(OUT/(f+'.parquet')).sort_values(keys).reset_index(drop=True)
    assert not a.duplicated(keys).any()
    for seed in SEEDS:
        b = pd.read_parquet(OUT/model/str(seed)/((H if station else f)+'.parquet')).sort_values(keys)
        ref = pd.read_parquet(LOCK/(('station' if station else 'train')+str(seed)+'.parquet'))
        ref = ref[ref['view']=='actual'] if station else ref[ref.family==f]
        ref = ref.sort_values(keys)
        for name,other,col in [(model,b,'prediction'),(DH,ref,'mean')]:
            for key in keys+(['y'] if station else ['visit','run','horizon','y']):
                np.testing.assert_array_equal(a[key].values,other[key].values)
            a[name+str(seed)] = other[col].values
            assert np.isfinite(a[name+str(seed)]).all()
    a.to_parquet(OUT/f'matched_{f}.parquet',index=False)
    return a


def single(b,kind,field,visit,cluster):
    y = b.y.values.astype(float)
    w = weights(b.visit.values) if visit else np.ones(len(b))
    x = b[field].values.astype(float)
    q = point(y,x,w)
    e = abs(x-y)
    pct = np.divide(100*e,y,out=np.zeros_like(y),where=y>0)
    sums = pd.DataFrame(dict(w=w,ae=w*e,sq=w*e**2,pw=w*(y>0),pct=w*pct)).groupby(cluster).sum()
    return q,sums


def paired(panel,ids,kind):
    labels = list(panel)
    mat = np.column_stack([panel[k].reindex(ids,fill_value=0).values for k in labels])
    rng = np.random.default_rng(15042)
    chunks = []
    for _ in range(20):
        draws = rng.integers(len(ids),size=(100,len(ids)))
        freq = np.stack([np.bincount(x,minlength=len(ids)) for x in draws]).astype(float)
        chunks.append(freq@mat)
    totals = np.vstack(chunks).reshape(2000,len(labels),5)
    assert (totals[:,:,[0,3]]>0).all()
    scores = np.stack([totals[:,:,1]/totals[:,:,0],np.sqrt(totals[:,:,2]/totals[:,:,0]),
                       totals[:,:,4]/totals[:,:,3]],axis=2)
    return {k:scores[:,j,:] for j,k in enumerate(labels)}


def score():
    locked = check_locked()
    data = {f:joined(f) for f in [H,E,'station']}
    pool = np.union1d(data[H].run,data[E].run)
    dh_scores = json.loads((REPORT/'task15d_evaluation.json').read_text())['results']
    comparisons,uncertainty = [],[]
    for f,a in data.items():
        station = f=='station'
        model = MODELS[int(not station)]
        for h in ([1,2,3] if station else [0,1,2,3]):
            b = a[a.horizon==h] if h else a
            view = 'station/actual/H'+str(h) if station else 'arrival/'+f+'/visit'+('/horizon/'+str(h) if h else '')
            tasks = STAT+[name+str(s) for name in (model,DH) for s in SEEDS]
            for length in ([24,48] if station else [0]):
                cluster = (b.hour.values//length if station else b.run.values)
                ids = (np.unique(a.hour.values//length) if station else pool)
                result = {k:single(b,f,k,not station,cluster) for k in tasks}
                boot = paired({k:v[1] for k,v in result.items()},ids,length)
                for j,m in enumerate(KEYS):
                    refs = [DH+str(s) for s in SEEDS]
                    dh = np.array([result[k][0][m] for k in refs])
                    np.testing.assert_allclose(dh,[dh_scores[str(s)][view]['mean_'+m] for s in SEEDS],rtol=1e-9)
                    for name in STAT+[model]:
                        columns = [name] if name in STAT else [name+str(s) for s in SEEDS]
                        base = np.array([result[k][0][m] for k in columns])
                        delta = np.mean([boot[k][:,j] for k in columns],0)-np.mean([boot[k][:,j] for k in refs],0)
                        low,high = np.percentile(delta,[2.5,97.5]) if len(ids)>=10 else (None,None)
                        uncertainty.append(dict(family=f,horizon=h,model=name,metric=m,block=length or 'run',
                            units=len(np.unique(cluster)),shared_pool=len(ids),draws=2000,sd=delta.std(ddof=1),
                            low=low,high=high,difference=base.mean()-dh.mean()))
                        if length==48:
                            continue
                        row = dict(family=f,horizon=h,model=name,metric=m,rows=len(b),
                            units=len(b) if station else b.visit.nunique(),
                            positives=int((b.y>0).sum()) if station else b[b.y>0].visit.nunique(),
                            baseline=base.mean(),sd=base.std(ddof=1) if len(base)>1 else None,
                            dh=dh.mean(),dh_sd=dh.std(ddof=1),improvement=improve(base.mean(),dh.mean()))
                        for i,s in enumerate(SEEDS):
                            row['dh_'+str(s)] = dh[i]
                            row['baseline_'+str(s)] = base[i] if len(base)>1 else None
                            row['improvement_'+str(s)] = improve(base[i%len(base)],dh[i])
                        comparisons.append(row)
    counts = {f:{str(k):int(v) for k,v in a.backoff.value_counts().items()} for f,a in data.items()}
    counts['missing_station_history'] = int(data['station'].persistence_missing.sum())
    return comparisons,uncertainty,counts,locked


def resources():
    resources = {}
    for name in MODELS:
        folder = OUT/name
        pilot = json.loads((folder/'pilot.json').read_text())
        for s in SEEDS:
            run = folder/str(s)
            rows = json.loads((run/'epochs.json').read_text())
            info = json.loads((run/'inference.json').read_text())
            assert len(rows)<=50 and (len(rows)==50 or rows[-1]['stale']==8)
            assert info['epoch']==1+int(np.argmin([r['validation']['score'] for r in rows]))
            for file in ('best','latest'):
                assert info[file]==sha(run/(file+'.pt'))
            t = pd.DataFrame(info.pop('timing'),columns=['t','family','prepare','model'])
            if name==MODELS[0]:
                t['family']='station'
            resources[name+str(s)] = dict(params=pilot['parameters'],epochs=len(rows),train_s=sum(x['train_s'] for x in rows),
                validation_s=sum(x['validation']['seconds'] for x in rows),validation=rows[-1]['low'],
                train_peak=max(x['allocated'] for x in rows),train_reserved=max(x['reserved'] for x in rows),
                ram=max(x['rss'] for x in rows),**info,
                timing={f:timing(g.model,g.prepare) for f,g in t.groupby('family')})
    cpu = pd.read_csv(OUT/'cpu.csv')
    for name in STAT:
        resources[name]=dict(params=0,allocated=0,timing={f:timing(g[name],0) for f,g in cpu.groupby('family')})
    return resources


def timing(x,prep):
    return dict(n=len(x),median_ms=np.median(x)*1000,p95_ms=np.percentile(x,95)*1000,
                prepared_median_ms=np.median(x+prep)*1000)


if __name__=='__main__':
    rows,intervals,counts,verified = score()
    pd.DataFrame(rows).to_csv(REPORT/'task15e_metrics.csv',index=False)
    pd.DataFrame(intervals).to_csv(REPORT/'task15e_paired.csv',index=False)
    before,after = [json.loads((OUT/(k+'.json')).read_text()) for k in ['before','after']]
    assert before==after
    d = dict(results=rows,paired=intervals,backoffs=counts,integrity=after,locked_files_verified=verified,
        resource=resources(),pilots={m:json.loads((OUT/m/'pilot.json').read_text()) for m in MODELS})
    (REPORT/'task15e_baseline_comparison.json').write_text(json.dumps(d,indent=2,allow_nan=False))
    print(counts)
