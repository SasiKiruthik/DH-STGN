"""Render the matched Task 15E results offline and audit saved checkpoint states."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scripts.compare15e import REPORT, OUT, MODELS, STAT, SEEDS, sha, check_locked

os.environ['MPLCONFIGDIR'] = str(OUT/'plot_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

stem = REPORT/'task15e_baseline_comparison'
data = json.loads(stem.with_suffix('.json').read_text())
resources = data['resource']
df = pd.DataFrame(data['results'])
primary = df[(df.horizon == 0) | (df.family == 'station')]
names = {'hourly_joint':'Hourly', 'event_driven':'Event', 'station':'Station'}


def audit():
    assert check_locked() == data['locked_files_verified']
    for model in MODELS:
        for seed in SEEDS:
            path = OUT/model/str(seed)
            r = resources[model+str(seed)]
            rows = json.loads((path/'epochs.json').read_text())
            assert len(rows) == r['epochs']
            for i, row in enumerate(rows, 1):
                scores = [x['validation']['score'] for x in rows[:i]]
                assert row['low'] == min(scores) and row['stale'] == i-1-np.argmin(scores)
                assert len(row['updates']) == (97 if model==MODELS[0] else 193)
                assert np.isfinite(row['updates']).all()
                if i < len(rows):
                    assert row['stale'] < 8
            assert len(rows)==50 or rows[-1]['stale']==8
            for key, n in [('best',r['epoch']),('latest',len(rows))]:
                file = path/(key+'.pt')
                assert sha(file)==r[key]
                state = torch.load(file,map_location='cpu',weights_only=True)
                # JSON arrays encode update tuples and stringify horizon keys.
                assert json.loads(json.dumps(state['rows'],allow_nan=False))==rows[:n]
                assert state['seed']==seed and state['rng']
                assert state['best']==r['validation'] and state['stale']==rows[n-1]['stale']
                assert state['optimizer']['state']
                tensors = list(state['model'].values())
                for slot in state['optimizer']['state'].values():
                    tensors.extend(t for t in slot.values() if torch.is_tensor(t))
                assert all(torch.isfinite(t).all() for t in tensors)


def figure():
    fig, axes = plt.subplots(1,2,figsize=(10,4.3),sharex=True)
    for ax, station in zip(axes,[False,True]):
        subset = primary[(primary.family=='station') & (primary.metric=='mae')] if station else primary[(primary.family!='station') & (primary.metric=='mae')]
        for i, (model,color) in enumerate(zip(['DH-STGN',MODELS[int(not station)],*STAT],
                                              ['#006960','#a34413','#58668c','#49444d'])):
            q = subset[subset.model==(MODELS[int(not station)] if i==0 else model)]
            val, sd = (q.baseline,q.sd) if i else (q.dh,q.dh_sd)
            y = np.arange(len(q))+(i-1.5)*.175
            ax.errorbar(val,y,xerr=sd.fillna(0),fmt='osD^'[i],color=color,capsize=3,ms=5)
            for v,t in zip(val,y):
                ax.text(v+1.4,t,f'{v:.2f}',va='center',fontsize=8)
            ax.text(.01+i*.25,1.01,['DH-STGN',('RSTGCN' if station else 'GAT mixture'),'History','Persistence'][i],
                    color=color,transform=ax.transAxes,fontsize=9,weight='bold')
        ax.set_yticks(range(len(q)),['H1','H2','H3'] if station else ['Hourly','Event'])
        ax.set(xlim=(0,40),ylim=(len(q)-.48,-.52),xlabel='Mean absolute error (minutes)')
        ax.set_title('Station delay' if station else 'Train arrival delay',loc='left',pad=26,weight='bold')
        ax.grid(axis='x',alpha=.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout(pad=1.5)
    for ext in ('svg','png'):
        fig.savefig(REPORT/('task15e_mae.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)


def report():
    lines = ["""# Task 15E · Essential baseline comparison

**PASS for scientific review of the four task-adapted comparisons.** Task 15D is accepted. No DH-STGN inference or fitting was repeated. Task 15F remains on hold.

DH-STGN had lower three-seed mean MAE and RMSE across all 33 matched comparisons per metric. Against GAT-LSTM-GRU-MoE its pooled MAE fell by 6.77% hourly and 5.57% event-driven. Positive-target MAPE instead rose by 1.96% and 4.53%. GAT had lower MAPE in seven of eight train strata. Percentage errors give small positive delays more influence. These summaries alone cannot identify which cases caused the reversal.

Against RSTGCN the station MAE reduction narrowed from 45.66% at H1 to 19.01% at H2 and 6.88% at H3. The short station test window limits generalization. These are comparisons of fixed implementations on one split. No significance or author-model superiority claim follows.

![Matched mean absolute errors](task15e_mae.svg)

Whiskers show sample SD for three seeds. History means Historical Mean. GAT mixture denotes the adapted GAT-LSTM-GRU-MoE. Both statistical methods are deterministic.

## Matched errors

Each cell gives the model mean ± sample SD where applicable. Brackets give DH-STGN improvement in percent, computed as 100 × (baseline − DH) / baseline. A negative value favors the baseline. MAE and RMSE use minutes. MAPE uses positive targets only and is in percent. Pooled train results weight each visit equally within each family, redistributing weight over its issues. Steps recompute weights within each step. Station results use actual-hour targets. Counts are issued rows / scoring units / positive units.

| Task | Counts | Error | DH-STGN | Historical Mean | Persistence | Applicable neural baseline |
|---|---|---|---|---|---|---|"""]
    for (f,h,m),g in df.groupby(['family','horizon','metric'],sort=False):
        a = g.iloc[0]
        label = names[f]+(f' H{h}' if h else ' pooled')
        cells = [label,f'{a.rows}/{a.units}/{a.positives}',m.replace('_pct','').upper(),f'{a.dh:.3f} ± {a.dh_sd:.3f}']
        for b in g.itertuples():
            sd = '' if pd.isna(b.sd) else f' ± {b.sd:.3f}'
            cells.append(f'{b.baseline:.3f}{sd} [{b.improvement:+.2f}%]')
        lines.append('| '+' | '.join(cells)+' |')
    lines.append("""
[Per-seed scores and improvements](task15e_metrics.csv) include all three metrics for 42, 123 and 2026. Horizon 0 means pooled. [Structured evidence](task15e_baseline_comparison.json) includes resources, pilots, checkpoint SHA-256 and integrity records.

## Paired differences

Differences are baseline minus DH-STGN, averaging seed-specific metrics after scoring. Shared resamples keep predictions paired. The [full table](task15e_paired.csv) includes 2,000 draws with seed 15042 from the union of 7,617 runs, including 7,604 hourly runs. Percentile intervals condition on the fitted seeds. For station targets only five 24-hour blocks and three 48-hour blocks were available. Report resampling SD as sensitivity only and suppress interval bounds. These draws do not add independent days.

| Task | Model | MAE gap (min) | Cluster | SD | 95% interval |
|---|---|---:|---|---:|---|""")
    for a in data['paired']:
        if a['metric']=='mae' and (not a['horizon'] or a['family']=='station'):
            ci = 'N/A' if a['low'] is None else f"{a['low']:.3f} to {a['high']:.3f}"
            lines.append(f"| {names[a['family']]} {a['horizon'] or ''} | {a['model']} | {a['difference']:.3f} | {a['block']} | {a['sd']:.3f} | {ci} |")
    lines.append("""
## Fidelity and fairness

The [pre-fit plan](task15e_plan.md) records fixed choices. All models use frozen chronological partitions and cutoff-known features. Training alone supplies normalization and priors. Exact label and identity equality was required against every saved Task 15D seed, including run, visit and step for train samples and station, hour and horizon for stations. Locked point scores were recomputed with relative tolerance 1e−9. No test-based selection or tuning.

* Historical Mean uses a minimum of five training observations per group. Service/station/step, station/step and family fallback handled 181,507 / 83,389 / 1,727 hourly and 328,826 / 49,662 / 436 event issues. No station hour-of-week group met the threshold here. Station and pooled priors served 295,259 and 374 rows.
* Persistence uses the last available active run update or last completed nonempty station-hour. No station case needed the historical fallback.
* The [RSTGCN preprint](https://arxiv.org/html/2510.01262v2) informs the five station features, recent three hours plus day/week branches, temporal and train-frequency/distance spatial attention, three Chebyshev terms, 64-channel graph and temporal convolutions and learned station fusion. The [repository](https://github.com/KoyenaChowdhury/RSTGCN/) did not yield verified executable author code. Final [journal text](https://doi.org/10.1109/TITS.2026.3726308) was unavailable for verification. This PyTorch adaptation uses the full 4,735-station network, missingness indicators, sparse neighbor attention with zero prior for missing distances, a normalized attention transition in the polynomial recurrence, joint H1–H3 ReLU outputs and masked MSE in hours. It departs from the zonal setup and paper training schedule.
* The [Wu et al. abstract](https://ieeexplore.ieee.org/abstract/document/11134098) supports graph attention, recurrent forecasting, expert mixing and an evolution loss. Exact author code, sequence rules, dimensions, gate and loss formula could not be verified. Our adaptation uses the as-of interaction graph, four 32-wide attention heads, nine state fields with masks, seven prior updates and current representation, 128-wide LSTM and GRU, station and scheduled lead conditioning and four softmax-mixed point experts for three stops. It uses visit-balanced MAE in hours and omits the unverified evolution penalty. This difference limits attribution to the architecture.
* Station outputs for GAT and train outputs for RSTGCN are N/A. Independent departure, probabilistic and severe classification comparisons are N/A. No artificial heads or composite across disjoint neural baselines. Published scores were excluded.

## Training and resources

Sequential Quadro P5000 fits used four CPU threads, AdamW, gradient norm cap 1, two warmup epochs then cosine decay, four graphs per update and patience eight within 50 epochs. Station training uses 386 hourly graphs in 97 groups including a final pair and scales the schedule by epoch fraction. GAT uses 193 groups of two hourly and two event graphs. Selection minimizes equal-weight validation MAE over three horizons or two families. RSTGCN stopped on patience in all seeds. GAT selected epoch 50 in all seeds, so improvements beyond the cap remain unknown.

Four backward groups per pilot without updates checked gradients, full validation and checkpoint round trips. The first GAT validation batch of 12 reserved 17.98 GB. Using four disconnected graphs and releasing excess cached memory reduced reservation with a validation difference below 2e−9 minutes. Training batches stayed fixed.

| Pilot | Parameters | Graphs/s | Peak allocated / reserved MiB | Projected s/epoch |
|---|---:|---:|---:|---:|""")
    for model,p in data['pilots'].items():
        lines.append(f"| {model} | {p['parameters']:,} | {p['train_graphs_s']:.2f} | {p['allocated']/2**20:.1f} / {p['reserved']/2**20:.1f} | {p['epoch_estimate_s']:.2f} |")
    lines.append("""
| Run | Selected / last | Validation MAE | Train / validation s | Fit GPU allocated / reserved MiB | Peak RAM GiB | Test GPU allocated / reserved MiB |
|---|---:|---:|---:|---:|---:|---:|""")
    for name,r in resources.items():
        if name not in STAT:
            lines.append(f"| {name} | {r['epoch']} / {r['epochs']} | {r['validation']:.4f} | {r['train_s']:.1f} / {r['validation_s']:.1f} | {r['train_peak']/2**20:.1f} / {r['train_reserved']/2**20:.1f} | {r['ram']/2**30:.2f} | {r['allocated']/2**20:.1f} / {r['reserved']/2**20:.1f} |")
    lines.append("""
Fit wall time including overhead was 584.14 s for RSTGCN and 4,565.12 s for GAT. Held-out neural passes took 4.55 and 308.26 s respectively across seeds. Statistical models use zero trainable parameters and CPU only. CPU times cover indexed lookup after constructing priors and history. GPU times cover synchronized forward calls. Prepared times include local staging. These workloads differ in outputs, graph size and preprocessing.

| Run | Family | Calls | Median ms | P95 ms | Prepared median ms |
|---|---|---:|---:|---:|---:|""")
    for name,r in resources.items():
        for f,t in r['timing'].items():
            lines.append(f"| {name} | {names[f]} | {t['n']} | {t['median_ms']:.4f} | {t['p95_ms']:.4f} | {t['prepared_median_ms']:.4f} |")
    lines.append(r"""
[Task 15D](task15d_evaluation.md) recorded 2,171,943 parameters, 110.30 ms mean of per-seed model medians across graph types and 371.58 / 508.00 MiB shared allocated / reserved across three resident models. Timing boundaries and residency preclude direct speedup ratios.

## Verification and reproducibility

Before and after records agree for five raw files, 35 physical and logical tables, frozen release and six DH-STGN checkpoints. 473 Task 15D inventory entries passed SHA-256 checks, excluding three living project documents. All 12 baseline checkpoint hashes match inference records. CPU loading verified finite weights and optimizer tensors, RNG presence, epoch logs, update counts, best scores and stopping counters. Recovery was inspected without additional training. The full suite passed 238 tests with one TorchScript deprecation warning.

Use the following from the repository root in a fresh reproduction workspace. Preserve existing evidence. Each fit resumes at an epoch boundary from latest.pt where present. Logs and states live under artifacts/results/task15e/{model}/{seed}/ as epochs.json, inference.json, best.pt and latest.pt. The two integrity snapshots bracket the experiment.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 -B -c "from scripts.gradient_diagnostics15c import verify; from scripts.baselines15e import OUT; import json; OUT.mkdir(parents=True,exist_ok=True); (OUT/'before.json').write_text(json.dumps(verify()))"
& $py -X utf8 -u -B -m scripts.train15e pilot RSTGCN
$env:PYTORCH_ALLOC_CONF='roundup_power2_divisions:4'
& $py -X utf8 -u -B -m scripts.train15e fit RSTGCN
& $py -X utf8 -u -B -m scripts.train15e pilot GAT-LSTM-GRU-MoE
& $py -X utf8 -u -B -m scripts.train15e fit GAT-LSTM-GRU-MoE
& $py -X utf8 -u -B -m scripts.train15e test RSTGCN
& $py -X utf8 -u -B -m scripts.train15e test GAT-LSTM-GRU-MoE
& $py -X utf8 -B -m scripts.statistical15e
& $py -X utf8 -B -c "from scripts.gradient_diagnostics15c import verify; from scripts.baselines15e import OUT; import json; (OUT/'after.json').write_text(json.dumps(verify()))"
& $py -X utf8 -B -m scripts.compare15e
& $py -X utf8 -B -m pytest -q tests --tb=short -p no:cacheprovider --basetemp="$env:TEMP\dhstgn15e-$([guid]::NewGuid())"
& $py -X utf8 -B -m scripts.report15e
```
""")
    stem.with_suffix('.md').write_text('\n'.join(lines),encoding='utf8')


if __name__ == '__main__':
    torch.set_num_threads(4)
    audit()
    figure()
    report()
