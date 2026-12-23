"""Offline paired Task 15F reporting. No new forward calls."""
import json
import os
import numpy as np
import pandas as pd
from scripts import report15d as ref
from scripts.evaluate15f import audit, read, OUT, MODES, SEEDS, save, STEPS

R = ref.REPORT
TASKS = ['arrival/'+f+'/visit' for f in ref.FAMILIES]+[f'station/actual/H{h}' for h in (1,2,3)]
LABELS = ['Hourly','Event','H1','H2','H3','Composite']
COLS = [['sample','visit','horizon','run','lead','station','y','cutoff','family','departure'],
        ['view','station','hour','horizon','size','matched','status','y','cutoff']]


def paired(v,base,variant):
    rng = np.random.default_rng(15042)
    for kind in ('run','24h','48h'):
        tasks = [k for k in base[42] if k.startswith(kind+'/')]
        ids = np.unique(np.concatenate([base[42][k].index.values for k in tasks]))
        # Draw clusters once per family of tasks, reusing seed and panel ordering.
        draws = []
        for _ in range(20):
            sample = rng.integers(len(ids),size=(100,len(ids)))
            draws.append(np.stack([np.bincount(r,minlength=len(ids)) for r in sample]))
        freq = np.vstack(draws).astype(float)
        for k in tasks:
            estimates = {}
            for a,panel in enumerate((base,variant)):
                for s in SEEDS:
                    frame = panel[s][k]
                    assert frame.index.equals(base[s][k].index)
                    sums = freq@frame.reindex(ids,fill_value=0).to_numpy()
                    for j,m in enumerate(frame.columns[1:],1):
                        x = np.divide(sums[:,j],sums[:,0],out=np.full(len(sums),np.nan),where=sums[:,0]>0)
                        estimates[a,s,m] = np.sqrt(x) if m=='mse' else x
            for m in base[42][k].columns[1:]:
                delta = np.stack([estimates[1,s,m]-estimates[0,s,m] for s in SEEDS])
                for s,x in zip((*SEEDS,'mean'),[*delta,delta.mean(0)]):
                    valid = np.isfinite(x)
                    n = len(base[42][k])
                    lo,hi = np.percentile(x,[2.5,97.5]) if n>=10 and valid.all() else (None,None)
                    yield dict(variant=v,seed=s,task=k,metric='rmse' if m=='mse' else m,units=n,
                               pool=len(ids),draws=int(valid.sum()),sd=np.nanstd(x,ddof=1),lo=lo,hi=hi)


def reduce(v):
    rows,blocks = {},{}
    directory = ref.BASE/'test' if v=='A0' else OUT/v/'test'
    timing = pd.read_parquet(directory/'timing.parquet')
    for s in SEEDS:
        frames = []
        for kind,cols in zip(('train','station'),COLS):
            path = ref.BASE/'test'/f'{kind}{s}.parquet'
            if v=='A0':
                df = pd.read_parquet(path)
            else:
                df = ref.load(directory,s,kind)
                pd.testing.assert_frame_equal(df[cols].reset_index(drop=True),
                    pd.read_parquet(path,columns=cols).reset_index(drop=True),check_exact=True,check_dtype=False)
                ref.score_frame(df,kind=='train')
            frames.append(df)
        train,station = frames
        row = rows[s] = {}
        ref.reduce_train(train,row,s,[])
        ref.reduce_station(station,row)
        t = timing[timing.seed==s]
        assert len(t)==6832 and not t.duplicated(['family','cutoff']).any()
        ref.efficiency(t,row)
        row['composite'] = dict(mae=sum(row[k]['mean_mae']/(4 if i<2 else 6) for i,k in enumerate(TASKS)))
        if v=='A0':
            locked = read(R/'task15d_evaluation.json')['results'][str(s)]
            for key in TASKS:
                for m in ['mean_mae','mean_rmse','mean_mape_pct','nll','crps','covered','width']:
                    np.testing.assert_allclose(row[key][m],locked[key][m],rtol=1e-9)
        blocks[s] = ref.blocks(train,station)
    return ref.cross(rows).assign(variant=v),blocks


def logs(runs):
    records = []
    for v in MODES:
        for s in SEEDS:
            info = runs[v+str(s)]
            updates,vals = {},{}
            with (OUT/v/str(s)/'progress.jsonl').open() as stream:
                for line in stream:
                    a = json.loads(line)
                    if 'loss' in a:
                        updates[a['step']] = a
                    if 'validation' in a:
                        vals[a['step']//STEPS] = a['validation']
            assert set(updates)==set(range(1,info['epochs']*STEPS+1))
            assert info['selected']==min(vals,key=lambda e:vals[e]['score'])
            for e in range(1,info['epochs']+1):
                group = [updates[i] for i in range((e-1)*STEPS+1,e*STEPS+1)]
                val = vals[e]
                assert val['graphs']==3294 and not val['partial']
                records.append(dict(variant=v,seed=s,epoch=e,validation=val['score'],
                    validation_s=val['seconds'],update_wall_s=sum(a['wall'] for a in group),
                    loss=np.mean([a['loss'] for a in group]),peak_norm=max(a['norm'] for a in group),
                    **{k:np.mean([a['terms'][k] for a in group]) for k in group[0]['terms']}))
    pd.DataFrame(records).to_csv(R/'task15f_training.csv',index=False)


def publish(df,runs,paired_rows):
    os.environ['MPLCONFIGDIR'] = str(OUT/'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pilot = read(OUT/'pilot.json')
    summary = df[((df.stratum.isin(TASKS)) & (df.metric=='mean_mae')) |
                 ((df.stratum=='composite') & (df.metric=='mae'))]
    matrix = summary.pivot(index='variant',columns='stratum',values='increase_pct').loc[list(MODES),TASKS+['composite']]
    fig,ax = plt.subplots(figsize=(8,4))
    limit = max(.1,np.abs(matrix.values).max())
    ax.imshow(matrix,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
    ax.set_xticks(range(6),LABELS)
    ax.set_yticks(range(5),list(MODES))
    for (i,j),x in np.ndenumerate(matrix.values):
        ax.text(j,i,f'{x:+.2f}%',ha='center',va='center',color='white' if abs(x)>.55*limit else 'black')
    ax.set_title('MAE change from A0   /   positive means larger error',pad=14)
    fig.tight_layout()
    for ext in ('svg','png'):
        fig.savefig(R/('task15f_change.'+ext),dpi=300)
    out = ['# Task 15F · Ablation study','',
        'PASS for review of matched comparisons. Task 15G remains on hold.',
        '![MAE change](task15f_change.svg)','',
        'Mean ± sample SD in minutes across seeds 42, 123 and 2026. Positive changes indicate higher error. '
        'The composite weights each train family by 1/4 and each station horizon by 1/6.','',
        '| Model | '+' | '.join(LABELS)+' |','|---|'+'---:|'*6]
    for v in ['A0',*MODES]:
        b = summary[summary.variant==v].set_index('stratum')
        out.append('| '+v+' | '+' | '.join(f"{b.loc[k,'mean']:.4f} ± {b.loc[k,'sd']:.4f}" for k in TASKS+['composite'])+' |')
    out += ['','## Interpretation','']
    notes = ['A1 removes edge conditioning jointly in SHGT and hierarchical attention. Scheduled query features remain.',
        'A3 retains the causal dilated tanh filters and irregular branch while removing the gate.',
        'A8 jointly disables both hierarchical directions while retaining SHGT.',
        'A9 removes the hierarchical penalty by setting its coefficient to zero.',
        'A10 retains probabilistic training and all heads. It jointly removes variance matching and uncertainty scaling from the consistency penalty using fixed one-minute Huber scaling.']
    for v,note in zip(MODES,notes):
        d = matrix.loc[v].iloc[:5]
        out.append(f'{note} The smallest and largest primary changes were {LABELS[d.argmin()]} ({d.min():+.3f}%) and {LABELS[d.argmax()]} ({d.max():+.3f}%). Composite change was {matrix.loc[v,"composite"]:+.3f}%.\n')
    out += ['These grouped changes cannot isolate every mechanism. No significance or causal claim follows. Departure duplicates arrival under unified dwell on the eligible subset. '
        'Paired differences use variant minus A0 with 2,000 shared run or target-hour block draws, RNG 15042, conditional on three seeds. Five daily and three 48-hour blocks support sensitivity SD only.',
        '', '## Resources and validation','',
        '| Run | Trainable | Selected / last | Validation MAE | Fit session h | Peak allocated / reserved MiB | Forward median ms |',
        '|---|---:|---:|---:|---:|---:|---:|']
    times = df[(df.stratum=='timing/all') & (df.metric=='model_median')].set_index('variant')
    for v in MODES:
        for s in SEEDS:
            r = runs[v+str(s)]
            out.append(f"| {v} / {s} | {pilot['pilots'][v]['params']} | {r['selected']} / {r['epochs']} | {r['score']:.5f} | {r['session_s']/3600:.3f} | {r['allocated_peak']/2**20:.1f} / {r['reserved_peak']/2**20:.1f} | {times.loc[v,str(s)]:.2f} |")
    out += ['', 'Session times exclude priming and prior interrupted sessions. The [training log](task15f_training.csv) separates update wall time and validation. '
        'All selected and terminal states passed fingerprint checks. The frozen release and original six production states matched the pilot. A0 uses saved Task 15D predictions only.',
        '', '[Metrics](task15f_metrics.csv) include per-seed values, sample SD, A0 contrasts, point errors, NLL, CRPS, 90% PICP (covered), MPIW (width), severe F1 and PR-AUC, complete-cohort hierarchy discrepancies and latency. Blank entries denote undefined metrics. '
        '[Paired resampling](task15f_paired.csv) uses the Task 15D metric subset. See [commands and design](task15f_plan.md).']
    save(R/'task15f_ablation.json',dict(pilot=pilot,runs=runs,integrity='matched',metrics=json.loads(df.to_json(orient='records',double_precision=15)),
        paired=json.loads(paired_rows.to_json(orient='records',double_precision=15))))
    (R/'task15f_ablation.md').write_text('\n'.join(out),encoding='utf8')


def main():
    runs = audit()
    logs(runs)
    base,blocks = reduce('A0')
    tables,intervals = [base],[]
    for v in MODES:
        assert read(OUT/v/'test/complete.json')==[runs[v+str(s)]['pins'] for s in SEEDS]
        scores,current = reduce(v)
        tables.append(scores)
        intervals.extend(paired(v,blocks,current))
    df = pd.concat(tables).merge(base[['stratum','metric','mean']].rename(columns={'mean':'a0'}),
                                 on=['stratum','metric'],how='left',validate='many_to_one')
    df['difference'] = df['mean']-df.a0
    df['increase_pct'] = 100*df.difference/df.a0.where((df.a0>0)&df.metric.isin(['mean_mae','mae']))
    df.to_csv(R/'task15f_metrics.csv',index=False)
    p = pd.DataFrame(intervals)
    p.to_csv(R/'task15f_paired.csv',index=False)
    assert audit()==runs
    publish(df,runs,p)


if __name__=='__main__':
    assert __debug__
    main()
