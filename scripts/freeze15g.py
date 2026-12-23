"""Release verification and one-time consolidation from accepted summaries only."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import numpy as np
import pandas as pd
import torch

from scripts.evaluate_dhstgn import SELECT, FILES, DESIGN, DHSTGN
from scripts.validate_learning_environment import verify_frozen
from scripts.compare15e import check_locked, ROOT, sha
from src.learning.data.input_validation import FrozenContract

R = ROOT/'reports/learning'
B = ROOT/'artifacts/results'
M = ROOT/'configs/learning_layer_release.json'
I = R/'task15g_integrity.json'
G = R/'task15g_final_scientific_report'
SEEDS = ('42','123','2026')
FAMILIES = ('hourly_joint','event_driven')
VAR = ['A0','A1','A3','A8','A9','A10']
FILES_G = ['PROJECT_CONTEXT.md','PROGRESS.md','scripts/freeze15g.py','configs/learning_layer_release.json'] + [
    'reports/learning/task15g_'+n for n in ['interface.md','final_scientific_report.md',
    'final_scientific_report.json','tables.csv','figures.md','inventory.csv','integrity.json']]
LIMITS = [
    'This September 2024 retrospective RSTGCN benchmark covers 26 September 08:00 to 1 October 00:00 exclusive. Strictly verified historical as-of eligibility was zero. Reconstructed dates, candidate clocks, retrospective cohorts and incomplete linkage constrain interpretation.',
    'Reported departure labels duplicate eligible arrivals. Unified dwell fixes extra dwell at zero on this dataset. No independent physical departure or dwell accuracy is established.',
    'Both research baselines are documented adaptations. Author-equivalent implementation and direct comparisons with published scores were unavailable.',
    'Matched diagnostics localized stronger seed-2026 backward amplification around the second SHGT attention residual. Its origin and any causal connection with error remain unresolved.',
    'Run resampling conditions on the fitted states. Five daily and three 48-hour blocks support station sensitivity summaries only. Neither three seeds nor more resamples establish temporal independence or statistical significance.',
    'A1 and A8 group mechanisms. A10 jointly removes variance matching and uncertainty scaling from consistency. Two selected states precede its nonzero weight. All four prediction heads remain active.',
    'No live deployment accuracy, external generalization or novelty claim follows. Preserve A0. No application checkpoint or ensemble has been selected.']

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def write(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')

def rel(p):
    return p.relative_to(ROOT).as_posix()

def inventory():
    paths = set()
    for pattern in ['src/**/*.py','configs/*.*','scripts/*.py','scripts/*.ps1','tests/**/*.py',
                    'docs/DH-STGN_Architecture.webp','ARCHITECTURE.md','reports/learning/*15[bcdef]*.*',
                    'reports/learning/task15d_figures/*','reports/learning/mathematical_design.*',
                    'reports/learning/experimental_protocol.md','artifacts/checkpoints/production/seed*/*.pt']:
        paths.update(ROOT.glob(pattern))
    for tag in ('task15d','task15e','task15f'):
        paths.update(p for p in (B/tag).rglob('*') if 'plot_cache' not in p.parts)
    paths.update(ROOT/f for f in FILES_G if f not in [rel(I),rel(M),'PROJECT_CONTEXT.md','PROGRESS.md'])
    return {rel(p):sha(p) for p in sorted(paths) if p.is_file() and p!=M}

def verify():
    z = read(R/'task15d_evaluation.json')
    e = read(R/'task15e_baseline_comparison.json')
    f = read(R/'task15f_ablation.json')
    pins = z['integrity']
    assert pins==e['integrity']==f['pilot']['record']['verified']
    assert verify_frozen()==pins['release']
    assert sha(ROOT/'docs/DH-STGN_Architecture.webp')==pins['release']['architecture_sha256']
    digest = hashlib.sha256(pins['release']['freeze_sha256'].encode())
    for p in sorted([*ROOT.glob('src/**/*.py'),*ROOT.glob('configs/*.*')]):
        if p!=M:
            digest.update(rel(p).encode())
            digest.update(p.read_bytes())
    assert digest.hexdigest()==pins['implementation']
    assert check_locked()==e['locked_files_verified']==f['pilot']['record']['locked']
    torch.set_num_threads(4)
    net = DHSTGN(FrozenContract.read(ROOT),DESIGN)
    count = sum(p.numel() for p in net.parameters() if p.requires_grad)
    heads = list(dict(net.heads.named_children()))
    assert count==2171943 and set(heads)=={'arrival','departure','station','severe'}
    states = []
    for (s,epoch,score),best,last in zip(SELECT,FILES[::2],FILES[1::2],strict=True):
        for p in [best,last]:
            assert sha(p)==pins['files'][rel(p)]
            state = torch.load(p,map_location='cpu',weights_only=True)
            assert state['signature'][1]==s and state['signature'][3]==pins['release']['freeze_sha256']
            assert state['best']==score and state['validated']-state['stale']==epoch
            assert state['step']==193*state['validated']
            assert state['stale']==(0 if p==best else 8)
            net.load_state_dict(state['model'],strict=True)
            assert all(torch.isfinite(t).all() for t in net.parameters())
            states.append(dict(seed=s,path=rel(p),sha256=pins['files'][rel(p)],epoch=state['validated'],
                role='validation-selected' if p==best else 'terminal',best_validation_mae_min=score))
    others = {}
    for stage,names in [('task15e',['RSTGCN','GAT-LSTM-GRU-MoE']),('task15f',VAR[1:])]:
        for name in names:
            for s in SEEDS:
                folder = B/stage/name/s
                if stage=='task15e':
                    record = e['resource'][name+s]
                    info = read(folder/'inference.json')
                    assert info['epoch']==record['epoch']
                else:
                    record = f['runs'][name+s]['pins']
                    info = read(folder/'complete.json')['pins']
                for k in ('best','latest'):
                    path = folder/(k+'.pt')
                    assert sha(path)==record[k]==info[k]
                    others[rel(path)] = record[k]
    return dict(dataset=pins['release'],original_implementation_sha256=digest.hexdigest(),
                trainable_parameters=count,heads=heads,production=states,comparison_pins=others,
                task15d_locked_entries=e['locked_files_verified'])

def consolidate():
    z = read(R/'task15d_evaluation.json')
    raw = z['results']
    e = pd.read_csv(R/'task15e_metrics.csv')
    f = pd.read_csv(R/'task15f_metrics.csv')
    result = []
    lines = ['# DH-STGN · Final learning and prediction results','',
        '**PASS for scientific review and release freeze.** Task 15F is accepted with its limitations. A0 remains the original production architecture. No application state was selected.','',
        'All tables summarize the same three fixed seeds (42, 123, 2026) with sample SD using divisor two. Historical Mean and Persistence are deterministic. The [long table](task15g_tables.csv) includes individual scores, paired references and denominators. [Figures](task15g_figures.md) · [Interface and reproduction](task15g_interface.md) · [Integrity](task15g_integrity.json).',
        '', '## Delay prediction','',
        'Use the predictive mean. Times are minutes. Each eligible visit has unit weight within its family and step, split over eligible issues. Pooled scores recompute weights. Station targets are actual-hour station means. RMSE takes the root after pooling squared errors. MAPE includes positive targets only. Counts show issued observations, scoring units and positive units.','']
    def table(headers):
        lines.extend(['| '+' | '.join(headers)+' |','|'+ '---|'*len(headers)])
    def row(*args):
        lines.append('| '+' | '.join(map(str,args))+' |')
    def put(model,key,m,values,n=None,units=None,pos=None,ref=None,sign=1):
        avg = mean(values)
        sd = stdev(values) if len(values)==3 else None
        pct = None if ref is None else (100*(avg-ref)/ref if sign==1 else 100*(avg-ref)/avg)
        result.append(dict(model=model,task=key,metric=m,rows=n,units=units,positive_units=pos,
            seeds=dict(zip(SEEDS,values)) if sd is not None else {},mean=avg,sample_sd=sd,
            reference_a0=ref,relative_pct=pct))
        return f'{avg:.4f}'+(f' ± {sd:.4f}' if sd is not None else '')
    def a0(k,m,support=None):
        b = raw['42'][support or k]
        values = [raw[s][k][m] for s in SEEDS]
        return put('A0',k,m,values,b.get('n'),b.get('units'),b.get('positive_units'))
    tasks = {}
    for name,fam in zip(['Hourly','Event'],FAMILIES):
        k = 'arrival/'+fam+'/visit'
        tasks[name]=k
        for h in (1,2,3):
            tasks[f'{name} visit {h}']=k+'/horizon/'+str(h)
        tasks[name+' departure']='departure/'+fam+'/visit'
        for s in SEEDS:
            for m in ('n','units','mean_mae','mean_rmse','mean_mape_pct','crps','nll','covered','width'):
                assert raw[s][k][m]==raw[s][tasks[name+' departure']][m]
    tasks.update({f'H{h}':f'station/actual/H{h}' for h in (1,2,3)})
    primary = [tasks[t] for t in ['Hourly','Event','H1','H2','H3']]
    table(['Target','Rows / units / positive','MAE','RMSE','MAPE %'])
    for name,k in tasks.items():
        b = raw['42'][k]
        row(name,' / '.join(f'{b[m]:,}' for m in ('n','units','positive_units')),
            *[a0(k,m) for m in ('mean_mae','mean_rmse','mean_mape_pct')])
    for s in SEEDS:
        np.testing.assert_allclose(sum(raw[s][k]['mean_mae']/(4 if j<2 else 6) for j,k in enumerate(primary)),
                                   raw[s]['composite']['mae'],rtol=1e-12)
    a0('composite','mae')
    lines.extend(['',f"**Composite MAE {result[-1]['mean']:.6f} ± {result[-1]['sample_sd']:.6f} minutes.** Each train family contributes 1/4 and each station horizon 1/6. The Task 15D opening SD of 0.5466 differs from the seed calculation, which rounds to 0.5465 at four decimals as in its table. Departure duplicates eligible arrival observations and adds no independent support.",
        '', '## Distribution and calibration','',
        'Central 90% intervals use reported train quantiles and continuous station quantiles. PICP is a fraction. MPIW and CRPS are in minutes. NLL uses natural logs and distinct discrete and continuous observation models. Compare within target type.',''])
    table(['Target','CRPS','NLL','PICP','MPIW'])
    for name,k in tasks.items():
        if 'departure' not in name:
            row(name,*[a0(k,m) for m in ('crps','nll','covered','width')])
    lines.extend(['','## Severe arrival delay','',
        'Positive at 60 minutes or above. Decisions use 0.5. PR-AUC is average precision. ECE uses ten probability bins. Counts and visit weights match the pooled train rows. [Reliability bins](task15d_reliability.csv).',''])
    table(['Family / score','Prevalence','F1','PR-AUC','ROC-AUC','Brier','ECE'])
    for fam in FAMILIES:
        for source in ['prob','derived']:
            k = f'severe/{fam}/visit/{source}'
            row(fam+' / '+('direct' if source=='prob' else 'distribution'),
                *[a0(k,m,'arrival/'+fam+'/visit') for m in ['prevalence','f1','pr_auc','roc_auc','brier','ece']])
    lines.extend(['','## Hierarchical agreement','',
        'Absolute discrepancies compare station and aggregate train moments for complete realized cohorts only. Fractions use all eligible station targets at the same horizon. These are internal discrepancies, not target errors.',''])
    table(['Horizon','Complete','Fraction','Mean gap (min)','Variance gap (min²)','Log variance gap'])
    for h in (1,2,3):
        k = f'hierarchy/actual/H{h}/complete'
        row(h,raw['42'][k]['n'],*[a0(k,m) for m in ['fraction','abs_mean_difference','abs_variance_difference','abs_log_variance_difference']])
    lines.extend(['','## Matched baselines','',
        'Each bracket gives 100 × (baseline − A0) / baseline using seed means. Positive favors A0. Same counts as above. GAT-LSTM-GRU-MoE covers trains and RSTGCN covers stations. Unsupported heads are N/A. [Adaptation details](task15e_baseline_comparison.md).',''])
    table(['Task','Baseline','MAE [Δ%]','RMSE [Δ%]','MAPE % [Δ%]'])
    for (fam,h,model),g in e.groupby(['family','horizon','model'],sort=False):
        k = f'station/actual/H{h}' if fam=='station' else f'arrival/{fam}/visit'+(f'/horizon/{h}' if h else '')
        cells=[]
        for m in ['mae','rmse','mape_pct']:
            b = g[g.metric==m].iloc[0]
            np.testing.assert_allclose([b['dh_'+s] for s in SEEDS],[raw[s][k]['mean_'+m] for s in SEEDS],rtol=1e-9)
            values = [float(b.baseline)] if pd.isna(b.sd) else [float(b['baseline_'+s]) for s in SEEDS]
            txt = put(model,k,'mean_'+m,values,int(b.rows),int(b.units),int(b.positives),float(b.dh),-1)
            np.testing.assert_allclose([result[-1]['mean'],result[-1]['relative_pct']],[b.baseline,b.improvement])
            cells.append(txt+f' [{b.improvement:+.2f}%]')
        if k in primary:
            row(next(label for label,value in tasks.items() if value==k),model,*cells)
    assert (e[e.metric.isin(['mae','rmse'])].improvement>0).all()
    lines.extend(['','A0 reduced MAE and RMSE against the evaluated adaptations. The largest primary MAE reduction against a neural comparator was station H1. GAT achieved lower pooled MAPE in both train families. See [matched paired estimates](task15e_paired.csv).','',
        '## Selected ablations','',
        'Percent change is 100 × (variant − A0) / A0. Negative favors the variant. The same eligible samples and three validation-selected seeds apply throughout.',''])
    table(['Model','Hourly','Event','H1','H2','H3','Composite','Δ %'])
    for v in VAR:
        cells=[]
        for k in primary+['composite']:
            m = 'mae' if k=='composite' else 'mean_mae'
            b = f[(f.variant==v)&(f.stratum==k)&(f.metric==m)].iloc[0]
            values = [float(b[s]) for s in SEEDS]
            base = [raw[s][k][m] for s in SEEDS]
            np.testing.assert_allclose([mean(values),stdev(values),mean(base)],[b['mean'],b.sd,b.a0])
            if v=='A0':
                np.testing.assert_allclose(values,base)
                cells.append(f"{b['mean']:.4f} ± {b.sd:.4f}")
            else:
                a=raw['42'][k]
                cells.append(put(v,k,m,values,a.get('n'),a.get('units'),a.get('positive_units'),mean(base)))
                np.testing.assert_allclose(result[-1]['relative_pct'],b.increase_pct)
            if k=='composite' and v in ('A3','A9'):
                assert all((y<x if v=='A3' else y>x) for x,y in zip(base,values))
        row(v,*cells,f'{b.increase_pct:+.3f}')
    lines.extend(['','A1 supports edge conditioning particularly at H1, with lower H3 error after removal. A3 improved composite MAE in all three matched seeds. Temporal gating superiority is unestablished. A8 supports bidirectional exchange on average. A9 supports consistency regularization across all seeds. A10 deteriorated substantially. Its selected epochs were 4, 2 and 3 in seed order, with only the first exposed to nonzero fixed-scale regularization. No test-driven substitution is warranted.',
        '', '## Sampling uncertainty','',
        'These are 95% percentile intervals for paired train MAE differences in minutes from 2,000 shared run-cluster draws, averaging fitted seed metrics. The sign follows the named subtraction. Sample SD above instead measures variation across seeds. [A0 intervals](task15d_uncertainty.csv) · [Ablation sensitivity](task15f_paired.csv).',''])
    table(['Contrast','Family','Run clusters','Lower','Upper'])
    for tag,filename in [('baseline','task15e_paired.csv'),('ablation','task15f_paired.csv')]:
        for b in pd.read_csv(R/filename).itertuples():
            if b.metric!='mae':
                continue
            if tag=='baseline':
                if b.horizon or b.model!='GAT-LSTM-GRU-MoE':
                    continue
                name,fam,lo,hi='GAT adaptation − A0',b.family,b.low,b.high
            else:
                if b.seed!='mean' or not b.task.endswith('/arrival'):
                    continue
                name,fam,lo,hi=b.variant+' − A0',b.task.split('/')[1],b.lo,b.hi
            assert b.draws==2000
            row(name,fam,b.units,f'{lo:+.4f}',f'{hi:+.4f}')
    lines.extend(['','## Computation','',
        'A0 has 2,171,943 trainable parameters. The Quadro P5000 evaluation shared preparation across three resident states. These are per-seed timing summaries across 6,832 graphs per seed. End-to-end includes preparation, transfer, forward and output processing. Offline scoring is excluded.',''])
    table(['Scope','Forward median ms','End-to-end median ms','P95 ms','Graphs/s'])
    for label in ['all',*FAMILIES]:
        row(label,*[a0('timing/'+label,m) for m in ['model_median','end_to_end_median','end_to_end_p95','graphs_s']])
    lines.extend(['',f"Shared peak VRAM was {raw['42']['timing/all']['allocated_bytes']/2**20:.2f} MiB allocated and {raw['42']['timing/all']['reserved_bytes']/2**20:.2f} MiB reserved. The full pass took {z['run']['elapsed']:.2f} seconds. [Baseline resources](task15e_baseline_comparison.md) and [ablation resources](task15f_ablation.md) use different workloads and timing boundaries.",
        '', '## Limits on interpretation','',*['- '+s for s in LIMITS],'',
        '[SHGT investigation](task15c_gradient_diagnostics.md) · [Task 15D](task15d_evaluation.md) · [Task 15E](task15e_baseline_comparison.md) · [Task 15F](task15f_ablation.md). Stop for review before Module 3.'])
    G.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(G.with_suffix('.json'),dict(seed_order=SEEDS,results=result,limitations=LIMITS,
        sign='Baselines use (baseline-A0)/baseline. Ablations use (variant-A0)/A0. Both in percent.',
        a0='validation-selected per seed',application_selection=None,report=lines))
    pd.json_normalize(result).to_csv(R/'task15g_tables.csv',index=False)

def indexes():
    text = ['# Existing figures','',
            'The first twelve panels describe the retrospective A0 evaluation. The final two compare matched MAE and relative ablation changes. Use SVG for publication.','']
    for file in [*sorted((R/'task15d_figures').glob('*.svg')),R/'task15e_mae.svg',R/'task15f_change.svg']:
        png = file.with_suffix('.png')
        assert file.is_file() and png.is_file()
        text.append(f'- [{file.stem.replace("_"," ")}]({file.relative_to(R).as_posix()}) · [PNG]({png.relative_to(R).as_posix()})')
    text.extend(['','## Training curves',''])
    for file in sorted(R.glob('task15*curves.svg')):
        text.append(f'- [{file.stem}]({file.name})')
    (R/'task15g_figures.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    pd.DataFrame([dict(path=f,action='append' if f.endswith(('PROGRESS.md','PROJECT_CONTEXT.md')) else 'create')
                  for f in FILES_G]).to_csv(R/'task15g_inventory.csv',index=False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['build','check'])
    build = parser.parse_args().action=='build'
    assert __debug__
    if build:
        assert not M.exists() and not I.exists()
        consolidate()
        indexes()
    else:
        assert sha(M)==read(I)['manifest_sha256']
    evidence = verify()
    files = inventory()
    if build:
        release = dict(release='DH-STGN Learning and Prediction 15G',status='frozen for scientific review',
            architecture='A0',application_checkpoint=None,selection='minimum validation composite per seed',
            limitations=LIMITS,verification=evidence,sha256=files,
            scope='Original implementation digest excludes only configs/learning_layer_release.json. The manifest is pinned separately. Mutable progress documents are outside the frozen set.')
        write(M,release)
        write(I,dict(recommendation='PASS for release review',manifest_sha256=sha(M),
              manifest=rel(M),pinned_files=len(files),evidence=evidence,
              regression='Reused Task 15F evidence of 243 passing tests. No suite rerun.',
              document_snapshot={p:sha(ROOT/p) for p in ['PROGRESS.md','PROJECT_CONTEXT.md']},
              changes=FILES_G,command='python -B -m scripts.freeze15g check'))
    assert read(M)['verification']==read(I)['evidence']==evidence
    assert read(M)['sha256']==files and read(I)['manifest_sha256']==sha(M)
    print('PASS',len(files),sha(M),flush=True)

if __name__=='__main__':
    main()
