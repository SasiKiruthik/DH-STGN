"""Render the scientific review from recorded results. Inventory generated separately at end."""
import csv
import json
from pathlib import Path
from scripts.report15d import ROOT, REPORT, BASE, digest

d = json.loads((REPORT/'task15d_evaluation.json').read_text())
r = d['results']
c = {(t['stratum'],t['metric']):t for t in d['cross_seed']}
sections = []


def add(s):
    sections.append(s.strip())


def table(headers,rows):
    def fmt(t):
        if t is None:
            return '—'
        if isinstance(t,float):
            return f'{t:.4f}'
        return str(t)
    add('\n'.join(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+
                  ['| '+' | '.join(map(fmt,row))+' |' for row in rows]))


def compare(pairs):
    table(['Measure','42','123','2026','Mean','Sample SD','Min','Max'],
          [[title,*[c[key,m][k] for k in ('42','123','2026','mean','sd','minimum','maximum')]]
           for title,key,m in pairs])


families = [('Hourly','hourly_joint'),('Event','event_driven')]
primary = [(label,'arrival/'+f+'/visit') for label,f in families]+[(f'H{h}',f'station/actual/H{h}') for h in (1,2,3)]
add("""# Task 15D · DH-STGN held-out scientific evaluation

**PASS recommended for review.** All selected states completed the full retrospective RSTGCN benchmark. The composite held-out MAE was **14.2000 ± 0.5466 minutes** across the three fixed seeds. The largest mean error occurred at station H3. Seed 2026 had higher MAE on all five primary components. Its documented SHGT amplification remains a limitation. The observed performance differences cannot establish a causal link.

[Full JSON](task15d_evaluation.json) · [Cross-seed CSV](task15d_metrics.csv) · [Paired uncertainty](task15d_uncertainty.csv) · [Reliability bins](task15d_reliability.csv) · [Scoring lock](task15d_lock.md) · [File inventory](task15d_inventory.csv)

This is a retrospective benchmark for 26 September 2024 08:00 through 1 October 00:00 exclusive. Date reconstruction, candidate clocks, realized cohort selection, incomplete linkage and whole-run quarantine limit interpretation. Strict historical as-of eligibility is zero. These results do not establish live deployment accuracy, statistical superiority or comparative performance against baselines.

## 1. Primary results

MAE in minutes using latent predictive means. The composite gives each visit-weighted train family 1/4 and each actual-hour station horizon 1/6. Selection was already fixed using validation. Sample SD uses divisor two.""")
compare([(label,key,'mean_mae') for label,key in primary]+[('Composite','composite','mae')])
add("""The selected epochs were 20, 26 and 14 respectively. The corresponding validation composites were 13.619717, 13.608276 and 14.583531 minutes. None of the test results influenced selection, weights, thresholds or calibration.

![Selected-state comparison](task15d_figures/05_seeds.png)

## 2. Support, exclusions and estimands

Every state processed 112 hourly and 6,720 event-driven graphs. Train eligibility and exact sample IDs, run IDs, scheduled visit steps, source visits and labels were rejoined against the frozen sidecars. Station keys, horizon, mean and cohort size were independently checked against the frozen station tables for both views. Key and mask digests agree across all three states. All 645,547 eligible train issues and 591,661 station rows across both views per state were retained. Zero delays remain genuine observations.""")
table(['Family','Eligible issues','Visits','Runs','No eligible exact visit','Already observed','Target ≤ issue','Valid ETD clock'],
      [[label,*[r['42']['eligibility/'+f][x] for x in ['issues','visits','runs']],
        *[d['run']['outcomes'][f+'/'+x] for x in ['no_eligible_exact_visit','already_observed','target_at_or_before_issue']],
        r['42']['eligibility/'+f]['valid_clock']] for label,f in families])
table(['Horizon','Issued per view','Boundary exclusions','Eligible actual','Unavailable actual','Eligible scheduled','Unavailable scheduled'],
      [[h,v['issued'],v['boundary_slots'],v['issued']-v['actual_unavailable'],v['actual_unavailable'],
        v['issued']-v['scheduled_unavailable'],v['scheduled_unavailable']] for h,v in d['station_masks'].items()])
add("""Station H1, H2 and H3 cover the next three individual one-hour windows. Boundary exclusions count grid positions whose full interval falls outside the split. Unavailable station targets have no eligible observed mean. They are never replaced with zero. Scheduled-hour results are a separate sensitivity view of the same issued distributions.

Within each family and reported stratum a visit with n eligible issues contributes weight 1/n per issue. RMSE takes the square root after pooling squared errors. Issue summaries give each issue unit weight. Station horizons count eligible station-hours once within horizon. H0 in the CSV pools issue rows across horizons. The target_macro entries instead give equal mass to each distinct station-hour across repeated issues. Positive MAPE uses 100 × |error| / y only for y > 0. Empty groups retain zero counts. Undefined MAPE for all-zero groups is left blank. All recorded numerical checks passed.

## 3. Point forecasts

Train medians use integer reported minutes. Station medians retain the continuous scale and zero atom. Bias in the ledger is prediction minus observed. Counts below use issues for train rows, including repeated predictions of a visit.""")
table(['Task','Rows','Positive','Zeros','Positive units','Mean RMSE','Mean MAPE %','Median MAE','Median RMSE','Median MAPE %'],
      [[label,*[r['42'][key][m] for m in ('n','positive','zero','positive_units')],
        *[c[key,m]['mean'] for m in ('mean_rmse','mean_mape_pct','median_mae','median_rmse','median_mape_pct')]]
       for label,key in primary])
add('### Scheduled visit position, lead and target delay\n\nEach row reports three-seed average visit-weighted mean MAE, RMSE and coverage. Counts are issued observations before visit averaging. Negative scheduled leads can occur when the conditional schedule is already past and the realized eligible arrival is still ahead. No lead uses the observed outcome as a feature.')
table(['Family','Stratum','Issues','Visits','MAE','RMSE','PICP'],
      [[label,tag,r['42'][key]['n'],r['42'][key].get('units',0),*[c.get((key,m),{}).get('mean') for m in ('mean_mae','mean_rmse','covered')]]
       for label,f in families for tag in ['horizon/1','horizon/2','horizon/3','lead_bin/negative','lead_bin/0_to_lt60',
          'lead_bin/60_to_lt180','lead_bin/ge180','lead_bin/unknown','severity/zero','severity/positive_lt30',
          'severity/30_to_lt60','severity/60_to_lt180','severity/ge180']
       for key in [f'arrival/{f}/visit/{tag}']])
add("""The CSV includes each seed, both issue and visit aggregation, and positive-support denominators for all strata. At ≥180 minutes mean visit-weighted MAE reached 49.58 hourly and 50.47 event-driven minutes.

### Reported departure and unified dwell

RSTGCN does not provide independently verified physical departure or dwell supervision. The approved residual is zero. Reported departure uses the same distribution as arrival. Candidate ETD minus ETA equaled modeled dwell on valid nonterminal clocks within 10⁻⁶ minutes absolute tolerance. All eligible arrival rows also had matching reported departure labels on this release. Exact equality of the two masks on eligible rows and equality of their metrics were verified. The hourly and event arrival scores above therefore also describe reported departure. The separate departure strata in the CSV are redundant observations, providing no independent evidence of physical departure prediction accuracy.

## 4. Probabilistic performance

Three-seed averages. NLL is in natural log units. CRPS and MPIW are in minutes. PICP uses inclusive endpoints. Gap is observed coverage minus 0.90.""")
table(['Task','NLL','CRPS','PICP','MPIW','Gap'],[[label,*[c[key,m]['mean'] for m in
      ('nll','crps','covered','width','coverage_gap')]] for label,key in primary])
add("""The reported train and departure law rounds the positive latent delay to integer minutes and includes the hurdle and first half-minute of continuous mass in the zero bin. Scoring used the existing FP64 log-bin likelihood and reported quantiles at 0.05, 0.50 and 0.95. Station NLL uses the zero atom or positive lognormal density in minutes. Density NLL is unit-dependent. Station intervals use continuous quantiles.

Discrete CRPS sums (S(k) − 1[k < y])² from integer k = 0, with S(k) = P(X ≥ k + 0.5). For K ≥ y the remaining sum is at most S(K) × E[Y], bounded using E[Y] ≤ q(exp(μ + σ²/2) + 0.5), with q the positive mixture probability. The per-row truncation budget was 10⁻⁵ minutes. Recomputing 1,026 rows per seed including maximum observed and predicted values with 10⁻⁸ tolerance changed scores by at most 0.00000209 minutes. For station CRPS the exact mixture identity is E|X − y| − ½E|X − X′|. The closed form uses the truncated lognormal first moment and the zero atom. Synthetic checks used independent quadrature and a 100,000-bin discrete reference.

Coverage exceeded nominal on average but fell to 88.05% hourly and 87.06% event-driven for visit-weighted delays ≥180 minutes. Outcome-conditioned differences are descriptive. The coverage figure uses issue weights. Marginal overcoverage cannot guarantee conditional reliability.

## 5. Severe-delay classification

The label is reported delay ≥60 minutes. The explicit sigmoid head and distribution-derived survival above 59.5 minutes both used probability ≥0.50. No finalized validation cutoff was located, so this rule was documented before test outcome access. No calibration was fitted. Ten equal-width bins include 1.0 in the last bin. ECE weights absolute bin calibration gaps by support. PR-AUC below uses step average precision. Trapezoidal PR area is also recorded. Table entries are visit-weighted averages over seeds.""")
table(['Family','Probability','Prevalence','Accuracy','Precision','Recall','F1','ROC-AUC','PR-AUC','Brier','ECE'],
      [[label,source,*[c[f'severe/{f}/visit/{src}',m]['mean'] for m in
        ('prevalence','accuracy','precision','recall','f1','roc_auc','pr_auc','brier','ece')]]
       for label,f in families for src,source in [('prob','Explicit'),('derived','Derived')]])
add('Integer confusion counts below are issue-weighted. Thresholded agreement and absolute probability differences use visit weights.')
table(['Family','Seed','TN','FP','FN','TP','Decision agreement','Mean probability gap (absolute)'],
      [[label,s,*[int(x[f'severe/{f}/issue/prob'][m]) for m in ('tn','fp','fn','tp')],
        *[x[f'agreement/{f}/visit'][m] for m in ('decision_agreement','mean_abs')]]
       for label,f in families for s,x in r.items()])
add("""## 6. Hierarchical consistency

Only complete cohorts with reconciled unique members and valid source rows enter discrepancy calculations. Partial and unmatched groups remain eligible station targets when their station labels are available. The CSV retains their support, sizes, average observed delay, point errors and interval coverage separately. The table reports three-seed means for complete groups. Mean discrepancy is direct station mean minus the average latent train mean. Absolute variance differences use min². Log gaps use log(1 + variance).""")
table(['View','H','Complete','Partial','Unmatched','Complete share','Signed mean','Abs mean','Abs variance','Abs log gap'],
      [[view,h,*[r['42'][prefix+k]['n'] for k in ('complete','partial','unmatched')],
        *[c[prefix+'complete',m]['mean'] for m in ('fraction','mean_difference','abs_mean_difference','abs_variance_difference','abs_log_variance_difference')]]
       for view in ['actual','scheduled'] for h in [1,2,3] for prefix in [f'hierarchy/{view}/H{h}/']])
table(['Actual horizon','Cohort','Count','Abs mean gap','Station MAE','PICP','Mean Huber','Log-variance Huber'],
      [[h,size,r['42'][k]['n'],*[c[k,m]['mean'] for m in ('abs_mean_difference','mean_mae','covered','mean_loss','log_variance_loss')]]
       for h in [1,2,3] for size in ['singleton','multi'] for k in [f'hierarchy/actual/H{h}/complete/{size}']])
add("""The train aggregate uses equicorrelation 0.10 and the approved variance of the equally weighted mean. The hierarchy score uses the uncertainty-normalized mean Huber term plus 0.10 times the log-variance Huber term. Within horizon the denominator is the number of eligible complete station-hours. The pooled target-macro sensitivity reweights complete repeated groups by inverse multiplicity. Actual-view complete support falls from 76.6% at H1 to 13.1% at H3. The gaps cannot be extrapolated to the unmatched population. No test gradients, consistency-removal experiments or additional training were run.

## 7. Paired uncertainty and seed sensitivity

The 2,000 bootstrap replicates use NumPy RNG seed 15042. Run resampling shares candidate-run draws across seeds, tasks and families. All visits and repeated issues in a run remain together. For station and hierarchy, contiguous calendar blocks are shared across seeds, stations, horizons and views. The window spans only five calendar dates and three aligned 48-hour blocks including partial boundaries. Reported temporal SDs are sensitivity measures. No 95% temporal interval is claimed. The station-stratified files retain aligned station, view and horizon keys.

The following 95% percentile intervals describe paired visit-weighted MAE differences in minutes, conditional on these checkpoints and the run resampling assumption. They omit between-training-run and shared temporal dependence. These are not significance tests or estimates of deployment performance.""")
table(['Task','Contrast','Run clusters','Bootstrap SD','2.5%','97.5%'],
      [[x['task'],x['contrast'],x['units'],x['sd'],x['lo'],x['hi']] for x in d['uncertainty']
       if x['task'].endswith('/arrival') and x['metric']=='mae' and '-' in x['contrast']])
add("""The complete uncertainty file covers primary errors, NLL, CRPS, coverage, explicit Brier and complete-group discrepancies where applicable. Nonlinear ranking metrics are descriptive. Cross-seed SD, range and seed-specific values are recorded separately for all consolidated metrics. No seed was excluded. The accepted [SHGT diagnostic](task15c_gradient_diagnostics.md) identified high backward amplification in seed 2026. Three selected states cannot establish that this caused any held-out difference.

## 8. Runtime and resources

One Quadro P5000, physical graph batch one, FP32 model and FP64 likelihood. Each selected model contained 2,171,943 trainable parameters with four retained heads in evaluation mode under inference_mode. No optimizer initialization, parameter updates or backpropagation. The evaluator used a process-local 1,536-snapshot and 640-station-hour cache, shared query indices and serial seed order 42, 123, 2026.""")
compare([(label,'timing/all',key) for label,key in [('Prep median ms','prep_median'),('Prep P95 ms','prep_p95'),
    ('Transfer median ms','transfer_median'),('Transfer P95 ms','transfer_p95'),('Model median ms','model_median'),
    ('Model P95 ms','model_p95'),('End-to-end median ms','end_to_end_median'),('End-to-end P95 ms','end_to_end_p95'),
    ('Model graphs/s','model_graphs_s'),('End-to-end graphs/s','graphs_s'),('Checkpoint bytes','checkpoint_bytes')]])
add(f"""Each graph was prepared and transferred once. Per-seed end-to-end latency adds that shared preparation and transfer to its synchronized forward, distribution transfer, output checks and candidate timing. It excludes other seeds, label joins, offline scoring and writes. Throughput is count divided by summed time. Timings include cold calls. Fixed ordering, caching and unrelated workstation load can affect small differences. Hourly and event end-to-end median latencies averaged 726.7 and 258.5 ms. See timing strata for graph sizes, edge and query counts and P95s.

The full shared pass including setup, label alignment and prediction writes took {d['run']['elapsed']:.2f} seconds ({6832/d['run']['elapsed']:.3f} unique graphs/s or {20496/d['run']['elapsed']:.3f} model forwards/s). Setup accounted for {d['run']['setup']:.2f} seconds. Primary offline scoring and resampling took {d['reduction_seconds']:.2f} seconds separately. Peak shared allocation was {r['42']['timing/all']['allocated_bytes']/2**20:.2f} MiB, reserved {r['42']['timing/all']['reserved_bytes']/2**20:.2f} MiB and peak evaluation process RAM {d['run']['peak_ram']/2**30:.2f} GiB. These high-water marks cover all three resident models.

## 9. Integrity, reproduction and handoff

Both attachments were identical. The accepted gradient audit and bounded diagnostics remain in force. Synthetic metric tests and a bounded training check on cutoffs 11580 and 13301 with all selected states preceded test execution. The regression suite passed 234 tests, including five evaluation tests, with one existing PyTorch deprecation warning. The full held-out pass ran once with no observed numerical failures or skipped graphs. Fingerprints of all six production checkpoints, all 35 physical and logical tables, five raw files and supporting release pins passed before and after. Only best.pt tensors were loaded for inference. Frozen release SHA-256 is `{d['integrity']['release']['freeze_sha256']}`.""")
table(['Production checkpoint','SHA-256 before and after'],[[k.split('production/')[-1],'`'+v+'`'] for k,v in d['integrity']['files'].items()])
add(r"""Run from F:\DH-STGN. These commands document the completed run. The evaluator refuses an existing split directory. Reproducing inference requires a fresh output workspace. Offline scoring and figure generation can use the retained ledgers.

```powershell
.\.venv\Scripts\python.exe -X utf8 -u -B -m scripts.evaluate_dhstgn --split train
.\.venv\Scripts\python.exe -X utf8 -B -m pytest -q tests --tb=short -p no:cacheprovider --basetemp="$env:TEMP\dhstgn15d-$([guid]::NewGuid())"
.\.venv\Scripts\python.exe -X utf8 -u -B -m scripts.evaluate_dhstgn --split test
.\.venv\Scripts\python.exe -X utf8 -u -B -m scripts.report15d --pilot
.\.venv\Scripts\python.exe -X utf8 -u -B -m scripts.report15d
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.check15d
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.figures15d
.\.venv\Scripts\python.exe -X utf8 -B -m scripts.handoff15d
```

Local artifacts under `artifacts/results/task15d/test` include train{seed}.parquet and station{seed}.parquet with identities, predictions, likelihood parameters and scores, issue_masks.parquet, station_strata{seed}.csv, timing.parquet, raw prediction batches, run.json and before/after verification. Frozen query and target indices supply the identity mapping. Unavailable station rows are recoverable by left joining the frozen issued grid to eligible predictions. The train directory contains only the bounded preflight. Inventory hashes cover the scripts, tests, updated documentation and results, excluding the self-referential inventory and ephemeral caches.

## 10. Figure gallery

Each figure is available as a 240 dpi PNG and a vector SVG. The numerical ledgers retain all rows, including tails outside displayed histogram ranges.""")
table(['Figure','Raster','Vector'],[[p.stem.replace('_',' '),f'[PNG](task15d_figures/{p.name})',f'[SVG](task15d_figures/{p.stem}.svg)']
     for p in sorted((REPORT/'task15d_figures').glob('*.png'))])
add('**Stop for scientific review.** No next task, baseline, ablation, retraining or deployment decision is authorized by this report.')
(REPORT/'task15d_evaluation.md').write_text('\n\n'.join(sections)+'\n',encoding='utf8')
files = [ROOT/x for x in ['PROGRESS.md','DEVELOPMENT_PLAN.md','PROJECT_CONTEXT.md','scripts/evaluate_dhstgn.py',
    'scripts/score15d.py','scripts/report15d.py','scripts/check15d.py','scripts/figures15d.py','scripts/handoff15d.py',
    'tests/test_evaluation15d.py']]
files += [p for p in REPORT.glob('task15d*') if p.is_file() and p.name!='task15d_inventory.csv']
files += list((REPORT/'task15d_figures').glob('*'))
files += [p for p in BASE.rglob('*') if p.is_file() and 'plot_cache' not in p.parts]
with (REPORT/'task15d_inventory.csv').open('w',newline='',encoding='utf8') as out:
    writer = csv.writer(out)
    writer.writerow(['path','bytes','sha256','change'])
    for p in sorted(files):
        writer.writerow([p.relative_to(ROOT).as_posix(),p.stat().st_size,digest(p),'updated' if p.parent==ROOT else 'created'])
print('Inventory',len(files))
