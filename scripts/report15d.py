"""Offline score reduction. No checkpoint inference or tuning."""
import json
import time
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import polars as pl
from scripts.score15d import point,severe,weights,crps

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'artifacts/results/task15d'
REPORT = ROOT/'reports/learning'
SEEDS = (42,123,2026)
FAMILIES = ('hourly_joint','event_driven')
STRATA = ['zero','positive_lt30','30_to_lt60','60_to_lt180','ge180']
LEADS = ['negative','0_to_lt60','60_to_lt180','ge180','unknown']


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def array(x):
    return x.to_numpy(dtype=float)


def load(directory,seed,task):
    return pl.read_parquet(sorted(directory.glob(f'{seed}_{task}_*.parquet'))).to_pandas()


def measures(df,visit=False):
    if df.empty:
        return dict(n=0)
    y = array(df.y)
    w = weights(df.visit.values) if visit else np.ones(len(y))
    out = dict(n=len(y),units=round(w.sum()),positive=int((y>0).sum()),zero=int((y==0).sum()),
               positive_units=round(w[y>0].sum()),target_mean=np.average(y,weights=w))
    for stat in ['mean','median']:
        out.update({stat+'_'+k:v for k,v in point(y,array(df[stat]),w).items()})
    for key in ['nll','crps','covered','width']:
        out[key] = np.average(array(df[key]),weights=w)
    out['coverage_gap'] = out['covered']-.9
    return out


def hierarchy(df):
    out = measures(df)
    if not len(df):
        return out
    out.update(mean_size=df['size'].mean(),matched_fraction=(df.matched/df['size']).mean())
    if (df.status=='complete').all():
        for key in ['mean_difference','variance_difference','log_variance_difference']:
            out[key] = df[key].mean()
            out['abs_'+key] = df[key].abs().mean()
        out.update(mean_loss=df.mean_loss.mean(),log_variance_loss=df.variance_loss.mean(),
                   combined_loss=(df.mean_loss+.1*df.variance_loss).mean(),denominator=len(df))
    return out


def score_frame(df,train):
    args = [array(df[k]) for k in ['y','logit','mu','sigma']]
    df['crps'] = crps(*args,train)
    assert np.isfinite(df[['mean','median','nll','crps','upper','lower']].to_numpy()).all()
    assert df.crps.min()>-1e-8 and (df.lower<=df['median']).all() and (df['median']<=df.upper).all()
    df['covered'] = (df.lower<=df.y)&(df.y<=df.upper)
    df['width'] = df.upper-df.lower
    df['severity'] = np.where(df.y==0,0,1+np.searchsorted([30,60,180],df.y,side='right'))
    df['error'] = df['mean']-df.y
    if train:
        df['lead_bin'] = np.where(df.lead.isna(),4,np.searchsorted([0,60,180],df.lead,side='right'))
        ix = np.unique(np.r_[np.linspace(0,len(df)-1,min(1024,len(df)),dtype=int),df.y.argmax(),df['mean'].argmax()])
        check = crps(*(a[ix] for a in args),True,1e-8)
        delta = abs(check-array(df.crps)[ix])
        assert delta.max()<=1.001e-5
        return dict(n=len(ix),max_change=delta.max(),mean_change=delta.mean())


def reduce_train(df,allrows,seed,reliability):
    assert df['sample'].is_unique and df.groupby('visit').run.nunique().max()==1
    assert (df.groupby('visit').y.nunique()==1).all()
    for family,a in df.groupby('family'):
        for task,b in [('arrival',a),('departure',a[a["departure"]])]:
            prefix = task+'/'+family+'/'
            for unit in ('visit','issue'):
                key = prefix+unit
                visit = unit=='visit'
                allrows[key] = measures(b,visit)
                for field,labels in [('horizon',[1,2,3]),('severity',STRATA),('lead_bin',LEADS)]:
                    for j,label in enumerate(labels):
                        part = b[b[field]==(label if field=='horizon' else j)]
                        allrows[key+'/'+field+'/'+str(label)] = measures(part,visit)
                if task=='departure':
                    continue
                w = weights(b.visit.values) if visit else np.ones(len(b))
                for source in ['prob','derived']:
                    s,bins = severe(b.y.values>=60,array(b[source]),w)
                    allrows['severe/'+family+'/'+unit+'/'+source] = s
                    for j,(n,m,pos,expected) in enumerate(bins):
                        reliability.append(dict(seed=seed,family=family,unit=unit,source=source,bin=j,
                            n=n,mass=m,positive=pos,expected=expected))
                gap = array(b.prob)-array(b.derived)
                allrows['agreement/'+family+'/'+unit] = dict(mean_abs=np.average(abs(gap),weights=w),
                    mse=np.average(gap**2,weights=w),bias=np.average(gap,weights=w),
                    decision_agreement=np.average((b.prob.values>=.5)==(b.derived.values>=.5),weights=w))
        allrows['eligibility/'+family] = dict(visits=a.visit.nunique(),runs=a.run.nunique(),
            valid_clock=int(a.timing_valid.sum()),departure=int(a.departure.sum()),
            unavailable_departure=int((~a.departure).sum()),issues=len(a))


def reduce_station(df,rows):
    assert not df.duplicated(['view','station','hour','horizon']).any()
    assert ((df.cutoff//60+df.horizon-1)==df.hour).all()
    for view,a in df.groupby('view'):
        for h in [0,1,2,3]:
            b = a[a.horizon==h] if h else a
            prefix = f'station/{view}/H{h}'
            rows[prefix] = measures(b)
            for j,label in enumerate(STRATA):
                rows[prefix+'/severity/'+label] = measures(b[b.severity==j])
            for kind in ['complete','partial','unmatched','ineligible']:
                part = b[b.status==kind]
                key = f'hierarchy/{view}/H{h}/'+kind
                rows[key] = dict(**hierarchy(part),fraction=len(part)/len(b))
                for size,mask in [('singleton',part['size']==1),('multi',part['size']>1)]:
                    rows[key+'/'+size] = hierarchy(part[mask])


def efficiency(t,rows):
    for f in ['all',*FAMILIES]:
        b = t if f=='all' else t[t.family==f]
        data = dict(n=len(b),graphs_s=len(b)/b.end_to_end.sum(),model_graphs_s=len(b)/b.model.sum(),
                    allocated_bytes=b.allocated.max(),reserved_bytes=b.reserved.max(),peak_rss=b.rss.max())
        for key in ['prep','transfer','model','output','end_to_end','train_nodes','edges','queries','stations']:
            z = array(b[key])*(1 if key in ('train_nodes','edges','queries','stations') else 1000)
            data.update({key+'_'+k:v for k,v in zip(['mean','median','p95'],[z.mean(),*np.percentile(z,[50,95])])})
        rows['timing/'+f] = data


def blocks(train,station):
    # Cluster sufficient statistics share a single resampling matrix across states and families.
    output = {}
    def collect(name,b,key,w,values):
        data = pd.DataFrame({'den':w,**{k:w*np.asarray(v) for k,v in values.items()}})
        output[name] = data.groupby(np.asarray(key)).sum()
    for family,b in train.groupby('family'):
        for label,f in [('arrival',b),('departure',b[b["departure"]])]:
            w = weights(f.visit.values)
            vals = dict(mae=f.error.abs(),mse=f.error**2,crps=f.crps,coverage=f.covered,nll=f.nll)
            if label=='arrival':
                vals.update(brier=(f.prob-(f.y>=60).astype(float))**2)
            collect('run/'+family+'/'+label,f,f.run,w,vals)
    for (view,h),b in station.groupby(['view','horizon']):
        for length in (24,48):
            base = f'{length}h/{view}/H{h}/'
            collect(base+'station',b,b.hour//length,np.ones(len(b)),
                    dict(mae=b.error.abs(),mse=b.error**2,coverage=b.covered,crps=b.crps,nll=b.nll))
            c = b[b.status=='complete']
            collect(base+'complete',c,c.hour//length,np.ones(len(c)),
                    dict(discrepancy=c.mean_difference.abs(),logvar=c.log_variance_difference.abs()))
    return output


def bootstrap(by_seed):
    rng = np.random.default_rng(15042)
    result = []
    for kind in ['run','24h','48h']:
        tasks = [k for k in by_seed[42] if k.startswith(kind+'/')]
        ids = np.unique(np.concatenate([by_seed[42][k].index.values for k in tasks]))
        panels,labels = [],[]
        for k in tasks:
            for seed in SEEDS:
                v = by_seed[seed][k].reindex(ids,fill_value=0)
                panels.append(v.to_numpy())
                labels.extend((k,seed,c) for c in v.columns)
        a = np.column_stack(panels)
        draws = []
        for _ in range(20):
            idx = rng.integers(len(ids),size=(100,len(ids)))
            draws.append(np.stack([np.bincount(row,minlength=len(ids)) for row in idx]).astype(float)@a)
        values = dict(zip(labels,np.vstack(draws).T))
        for k in tasks:
            for m in by_seed[42][k].columns[1:]:
                estimates = {}
                for s in SEEDS:
                    den = values[k,s,'den']
                    num = values[k,s,m]
                    x = np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
                    estimates[str(s)] = np.sqrt(x) if m=='mse' else x
                for left,right in [('123','42'),('2026','42'),('2026','123')]:
                    estimates[left+'-'+right] = estimates[left]-estimates[right]
                for contrast,x in estimates.items():
                    support = len(by_seed[42][k])
                    row = dict(task=k,metric='rmse' if m=='mse' else m,contrast=contrast,units=support,
                               shared_pool=len(ids),draws=np.isfinite(x).sum(),sd=np.nanstd(x,ddof=1))
                    if support>=10 and np.isfinite(x).all():
                        row['lo'],row['hi'] = np.percentile(x,[2.5,97.5])
                    result.append(row)
    return pd.DataFrame(result)

def cross(rows,seeds=SEEDS):
    result = []
    for key in sorted(set().union(*(x.keys() for x in rows.values()))):
        for metric in sorted(set().union(*(x.get(key,{}).keys() for x in rows.values()))):
            v = {str(s):rows[s].get(key,{}).get(metric) for s in seeds}
            obs = [float(x) for x in v.values() if x is not None]
            assert np.isfinite(obs).all()
            result.append(dict(stratum=key,metric=metric,**v,defined=len(obs),
                mean=np.mean(obs) if len(obs)==3 else None,sd=np.std(obs,ddof=1) if len(obs)==3 else None,
                minimum=min(obs) if len(obs)==3 else None,maximum=max(obs) if len(obs)==3 else None))
    return pd.DataFrame(result)


def identities(df,cols):
    return hashlib.sha256(pd.util.hash_pandas_object(df[cols],index=False).values.tobytes()).hexdigest()


def coverage(directory,timing,station,train):
    root = ROOT/'data/graphs/rstgcn_v1'
    sub = root/'supervision'
    ledger = []
    for f in FAMILIES:
        query = pl.scan_parquet(sub/f'{f}_train_queries.parquet').filter(pl.col('split')=='test')
        lab = pl.scan_parquet(sub/f'{f}_train_supervision.parquet')
        frame = query.select('sample_id','cutoff_minute','station_step','run_index').join(lab,on='sample_id').collect()
        assert frame.height==timing[timing.family==f].queries.sum()
        actual = train[train.family==f].sort_values('sample')
        target = frame.filter('target_available').sort('sample_id')
        for left,right in [('sample','sample_id'),('run','run_index'),('visit','source_row_number'),
                           ('cutoff','cutoff_minute'),('horizon','station_step'),('y','arrival_delay_minutes'),
                           ('departure','valid_reported_departure_label')]:
            np.testing.assert_array_equal(actual[left].values,target[right].to_numpy())
        ledger.append(frame.select('sample_id','target_available','supervision_outcome',
                     'valid_reported_departure_label','realized_lead_minutes').with_columns(pl.lit(f).alias('family')))
    pl.concat(ledger).write_parquet(directory/'issue_masks.parquet')
    idx = pl.read_parquet(sub/'station_forecast_index.parquet').filter(pl.col('split')=='test')
    n = pl.scan_parquet(root/'static/station_nodes.parquet').select(pl.len()).collect().item()
    support = {}
    for h in [1,2,3]:
        slots = idx.filter(pl.col('horizon_hours')==h).height
        support[h] = dict(issued=slots*n,boundary_slots=(112-slots)*n)
        for view in ['actual','scheduled']:
            a = station[(station.view_name==view)&(station.horizon==h)]
            support[h][view+'_unavailable'] = n*slots-len(a)
    assert sum(x['issued'] for x in support.values())==timing.stations.sum()
    return support


def main(pilot=False):
    start = time.perf_counter()
    directory = BASE/('train' if pilot else 'test')
    assert (directory/'after.json').read_bytes()==(directory/'before.json').read_bytes()
    run = json.loads((directory/'run.json').read_text())
    timing = pd.read_parquet(directory/'timing.parquet')
    blocks_by_seed,rows,checks,hashes = {},{},{},{}
    reliability = []
    for seed in SEEDS:
        print('Scoring',seed,flush=True)
        t = timing[timing.seed==seed]
        assert len(t)==run['graphs'] and not t.duplicated(['family','cutoff']).any()
        train,station = [load(directory,seed,task) for task in ['train','station']]
        hashes[seed] = [identities(train,['sample','visit','horizon','run','lead','station','y','cutoff','family','departure']),
                        identities(station,['view','station','hour','horizon','size','matched','status','y','cutoff'])]
        assert hashes[seed]==hashes[42]
        if not pilot and seed==42:
            assert run['graphs']==6832 and (t.family==FAMILIES[0]).sum()==112
            support = coverage(directory,t,station.rename(columns={'view':'view_name'}),train)
        checks[seed] = score_frame(train,True)
        score_frame(station,False)
        row = rows[seed] = {}
        reduce_train(train,row,seed,reliability)
        reduce_station(station,row)
        efficiency(t,row)
        row['timing/all'].update(parameters=2171943,checkpoint_bytes=run['files'][str(seed)])
        row['composite'] = dict(mae=sum(row['arrival/'+f+'/visit']['mean_mae']/4 for f in FAMILIES)+
                                     sum(row[f'station/actual/H{h}']['mean_mae']/6 for h in (1,2,3)))
        blocks_by_seed[seed] = blocks(train,station)
        if not pilot:
            train.to_parquet(directory/f'train{seed}.parquet',index=False)
            station.to_parquet(directory/f'station{seed}.parquet',index=False)
            station.groupby(['view','station','horizon']).agg(n=('error','size'),bias=('error','mean'),
                mae=('error',lambda v:v.abs().mean()),picp=('covered','mean')).to_csv(directory/f'station_strata{seed}.csv')
        print(row['composite'],checks[seed],flush=True)
    df = cross(rows)
    if pilot:
        return
    intervals = bootstrap(blocks_by_seed)
    intervals.to_csv(REPORT/'task15d_uncertainty.csv',index=False)
    pd.DataFrame(reliability).to_csv(REPORT/'task15d_reliability.csv',index=False)
    df.to_csv(REPORT/'task15d_metrics.csv',index=False)
    result = dict(run=run,integrity=json.loads((directory/'after.json').read_text()),matched_rows=hashes,
                  crps_convergence=checks,station_masks=support,results=rows,cross_seed=json.loads(df.to_json(orient='records',double_precision=15)),
                  uncertainty=json.loads(intervals.to_json(orient='records')),numerical_failures=[],
                  reduction_seconds=time.perf_counter()-start)
    (REPORT/'task15d_evaluation.json').write_text(json.dumps(result,indent=2,allow_nan=False,default=lambda x:x.item()))


if __name__=='__main__':
    import sys
    main('--pilot' in sys.argv)
