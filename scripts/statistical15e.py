"""Training-only historical priors and as-of persistence for the two approved statistical references."""
from time import perf_counter
import json
import numpy as np
import pandas as pd
import polars as pl
from scripts.baselines15e import GraphLoader,ROOT,GRAPHS,OUT,H,E,train_rows,station_rows


def lookup(df,keys):
    g = df.groupby(keys).y.agg(['size','mean'])
    return g.loc[g['size']>=5,'mean'].to_dict()


def completed_grid(observations,n,hours):
    # Store last nonempty hour strictly before each issue hour.
    last = np.full((hours+1,n),-1,dtype=np.int32)
    values = np.full((hours+1,n),np.nan)
    h,s,y = observations
    last[h+1,s] = h
    values[h,s] = y
    return values[np.maximum.accumulate(last,axis=0),np.arange(n)]


def stats():
    loader = GraphLoader(GRAPHS,ROOT)
    times = []
    u = loader.index.updates
    for f in [H,E]:
        a = train_rows(loader,'train',f).filter('target_available').to_pandas()
        b = train_rows(loader,'test',f).to_pandas()
        a = a.drop_duplicates(['service','station','horizon','visit'])
        full = lookup(a,['service','station','horizon'])
        back = lookup(a.drop_duplicates(['station','horizon','visit']),['station','horizon'])
        pooled = a.drop_duplicates('visit').y.mean()
        refs = b['update'].to_numpy()
        assert np.array_equal(u['run_index'][refs],b.run.values)
        assert (u['state_start'][refs]<=b.cutoff.values).all() and (u['active_until'][refs]>b.cutoff.values).all()
        history = np.empty(len(b))
        persist = history.copy()
        fallback = np.zeros(len(b),dtype=int)
        service,station,step = b.service.values,b.station.values,b.horizon.values
        for t,ix in b.groupby('cutoff',sort=False).indices.items():
            start = perf_counter()
            for i in ix:
                key = int(service[i]),int(station[i]),int(step[i])
                if key in full:
                    history[i] = full[key]
                elif key[1:] in back:
                    history[i],fallback[i] = back[key[1:]],1
                else:
                    history[i],fallback[i] = pooled,2
            mid = perf_counter()
            x = u['latest_arrival_delay_minutes'][refs[ix]]
            persist[ix] = np.where(np.isfinite(x),x,history[ix])
            times.append([f,int(t),len(ix),mid-start,perf_counter()-mid])
        b['Historical Mean'],b['Persistence'],b['backoff'] = history,persist,fallback
        b[b.target_available][['sample','visit','run','horizon','y','Historical Mean','Persistence','backoff']].to_parquet(
            OUT/f'{f}.parquet',index=False)
    tr = station_rows(loader,'train').to_pandas().drop_duplicates(['station','hour'])
    tr['week'] = tr.hour%168
    full = lookup(tr,['station','week'])
    prior = lookup(tr,['station'])
    pooled = tr.y.mean()
    n = loader.stations.height
    obs = loader._feature('station_hour_observations').filter(pl.col('arrival_count')>0).collect().join(
        loader.stations,on='station_code')
    assert obs.select((pl.col('available_from')==pl.col('history_interval_start')+pl.duration(hours=1)).all()).item()
    grid = completed_grid([obs[k].to_numpy() for k in ('history_hour','station_index','arrival_mean_minutes')],n,720)
    b = station_rows(loader,'test').to_pandas()
    b['Historical Mean'] = b['Persistence'] = np.nan
    back = np.array([prior.get(i,pooled) for i in range(n)])
    b['backoff'] = 0
    b['persistence_missing'] = False
    for t,ix in b.groupby('cutoff').indices.items():
        h = int(t)//60
        k = min(3,720-h)
        start = perf_counter()
        predicted = np.array([[full.get((j,(h+z)%168),back[j]) for j in range(n)] for z in range(k)])
        mid = perf_counter()
        persistence = np.where(np.isfinite(grid[h]),grid[h],predicted)
        times.append(['station',int(t),n*k,mid-start,perf_counter()-mid])
        pos,st = b.horizon.values[ix].astype(int)-1,b.station.values[ix]
        b.loc[ix,'Historical Mean'] = predicted[pos,st]
        b.loc[ix,'Persistence'] = persistence[pos,st]
        b.loc[ix,'persistence_missing'] = ~np.isfinite(grid[h,st])
        b.loc[ix,'backoff'] = [0 if (s,(h+z)%168) in full else (1 if s in prior else 2) for s,z in zip(st,pos)]
    assert np.isfinite(b[['Historical Mean','Persistence']]).all().all()
    b.to_parquet(OUT/'station.parquet',index=False)
    pd.DataFrame(times,columns=['family','cutoff','issued','Historical Mean','Persistence']).to_csv(OUT/'cpu.csv',index=False)


if __name__=='__main__':
    stats()
