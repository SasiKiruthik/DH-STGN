"""Reconcile completed logs and add study-specific findings to the generated report."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root/'artifacts/results/task15f'
stem = root/'reports/learning/task15f_ablation'
data = json.loads(stem.with_suffix('.json').read_text())
metrics = pd.read_csv(stem.with_name('task15f_metrics.csv'))
totals = dict(epochs=0,updates=0,replayed=0,fit_s=0.,test_s=0.,patience=0)
for v in data['pilot']['pilots']:
    totals['test_s'] += json.loads((out/v/'test/run.json').read_text())['elapsed']
    for seed in (42,123,2026):
        path = out/v/str(seed)
        run = data['runs'][v+str(seed)]
        n = run['epochs']
        assert n<=50 and (n==50 or run['stale']==8)
        totals['patience'] += int(run['stale']==8)
        for k,h in run['pins'].items():
            assert hashlib.sha256((path/(k+'.pt')).read_bytes()).hexdigest()==h
        scores,steps = [],set()
        with (path/'progress.jsonl').open() as stream:
            for line in stream:
                a = json.loads(line)
                if 'validation' in a:
                    scores.append(a['validation']['score'])
                    assert a['step']==193*len(scores) and a['validation']['graphs']==3294
                    assert len(scores)-1-np.argmin(scores)<=8
                if 'loss' in a:
                    assert np.isfinite([a['loss'],a['norm'],a['clipped'],*a['terms'].values()]).all()
                    assert a['clipped']<=1.00001
                    expected = 0 if v=='A9' else min(5,max(0,a['epoch']-3))*.02
                    assert abs(a['coefficients']['hierarchy']-expected)<1e-10
                    totals['replayed'] += int(a['step'] in steps)
                    steps.add(a['step'])
        assert steps==set(range(1,193*n+1)) and len(scores)==n
        assert np.argmin(scores)+1==run['selected'] and min(scores)==run['score']
        totals['updates']+=len(steps)
        totals['epochs']+=n
        totals['fit_s']+=run['session_s']
totals.update(train_graphs=4*totals['updates'],validation_graphs=3294*totals['epochs'])
print(totals)
data['execution']=totals
title = '## Scientific review notes'
lines = [title,'',
    'A3 had lower composite MAE in each matched seed and lower mean MAE across all five tasks. '
    'Its paired mean hourly and event MAE differences had conditional run-bootstrap 95% intervals of −0.127 to −0.098 and −0.116 to −0.091 minutes. '
    'Hourly severe F1 was slightly lower. These results give no consistent support for a gating advantage on this split. Keep A0 fixed to avoid test-driven selection.',
    '',
    'A1 improved H3 and hourly CRPS despite worse H1 and composite MAE. A8 improved composite MAE for seed 42 only. '
    'A9 increased composite error for all seeds and increased H1 mean and variance discrepancies. These patterns are specific to the selected checkpoints and short observation window.',
    '',
    '**A10 interpretation matters.** Seeds 42, 123 and 2026 selected epochs 4, 2 and 3. Only seed 42 selected a state trained with a nonzero consistency weight (0.02). '
    'All three fits continued beyond warmup. The observed gap includes the effects of early selection and training trajectory. It cannot quantify a standalone effect of variance matching, uncertainty scaling or probabilistic prediction. '
    'The hierarchy combined_loss field in evaluation uses the common A0 diagnostic formula. The training log hierarchy column is the variant-specific raw term before weighting.',
    '',
    '### Supporting results',
    '',
    'Three-seed means for hourly arrival and severe predictions, with absolute station H1 discrepancies on complete cohorts. PICP is a fraction for the nominal 90% interval. Width and mean discrepancy are in minutes, variance discrepancy in minutes squared.',
    '',
    '| Model | RMSE | MAPE % | CRPS | NLL | PICP | MPIW | F1 | PR-AUC | Mean gap | Variance gap |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for v,g in metrics.groupby('variant',sort=False):
    z = g.set_index(['stratum','metric'])['mean']
    values = [z['arrival/hourly_joint/visit',m] for m in ('mean_rmse','mean_mape_pct','crps','nll','covered','width')]
    values += [z['severe/hourly_joint/visit/prob',m] for m in ('f1','pr_auc')]
    values += [z['hierarchy/actual/H1/complete',m] for m in ('abs_mean_difference','abs_variance_difference')]
    lines.append('| '+v+' | '+' | '.join(f'{x:.4f}' for x in values)+' |')
lines += ['','### Execution audit','',
    f"{totals['epochs']} epochs, {totals['updates']:,} retained updates, {totals['train_graphs']:,} training and {totals['validation_graphs']:,} validation graphs. "
    f"{totals['patience']} patience stops. A1 seed 123 reached epoch 50. Completed fit sessions totaled {totals['fit_s']/3600:.2f} hours and evaluation passes {totals['test_s']/3600:.2f} hours. "
    'The RAM guard stopped A8 seed 123 after one update. The verified step-zero state was restored in a fresh process. One update was replayed and counted once. Session totals exclude downtime and the interrupted attempt. '
    'All 30 ablation state hashes, update ranges, finite logged objectives, gradient norms, clipping, hierarchy schedules, validation counts and selections passed reconciliation. The full regression suite passed 243 tests with one TorchScript deprecation warning.']
report = stem.with_suffix('.md')
report.write_text(report.read_text(encoding='utf8').split(title)[0].rstrip()+'\n\n'+'\n'.join(lines)+'\n',encoding='utf8')
stem.with_suffix('.json').write_text(json.dumps(data,allow_nan=False,indent=2))
