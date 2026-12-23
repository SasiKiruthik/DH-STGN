# Task 15D · DH-STGN held-out scientific evaluation

**PASS recommended for review.** All selected states completed the full retrospective RSTGCN benchmark. The composite held-out MAE was **14.2000 ± 0.5466 minutes** across the three fixed seeds. The largest mean error occurred at station H3. Seed 2026 had higher MAE on all five primary components. Its documented SHGT amplification remains a limitation. The observed performance differences cannot establish a causal link.

[Full JSON](task15d_evaluation.json) · [Cross-seed CSV](task15d_metrics.csv) · [Paired uncertainty](task15d_uncertainty.csv) · [Reliability bins](task15d_reliability.csv) · [Scoring lock](task15d_lock.md) · [File inventory](task15d_inventory.csv)

This is a retrospective benchmark for 26 September 2024 08:00 through 1 October 00:00 exclusive. Date reconstruction, candidate clocks, realized cohort selection, incomplete linkage and whole-run quarantine limit interpretation. Strict historical as-of eligibility is zero. These results do not establish live deployment accuracy, statistical superiority or comparative performance against baselines.

## 1. Primary results

MAE in minutes using latent predictive means. The composite gives each visit-weighted train family 1/4 and each actual-hour station horizon 1/6. Selection was already fixed using validation. Sample SD uses divisor two.

| Measure | 42 | 123 | 2026 | Mean | Sample SD | Min | Max |
|---|---|---|---|---|---|---|---|
| Hourly | 9.1881 | 9.0832 | 10.1050 | 9.4587 | 0.5621 | 9.0832 | 10.1050 |
| Event | 8.8836 | 8.8886 | 9.7783 | 9.1835 | 0.5151 | 8.8836 | 9.7783 |
| H1 | 11.8631 | 11.9148 | 13.1530 | 12.3103 | 0.7302 | 11.8631 | 13.1530 |
| H2 | 20.1869 | 20.1937 | 21.4401 | 20.6069 | 0.7216 | 20.1869 | 21.4401 |
| H3 | 23.9798 | 24.4147 | 24.5632 | 24.3192 | 0.3032 | 23.9798 | 24.5632 |
| Composite | 13.8562 | 13.9135 | 14.8302 | 14.2000 | 0.5465 | 13.8562 | 14.8302 |

The selected epochs were 20, 26 and 14 respectively. The corresponding validation composites were 13.619717, 13.608276 and 14.583531 minutes. None of the test results influenced selection, weights, thresholds or calibration.

![Selected-state comparison](task15d_figures/05_seeds.png)

## 2. Support, exclusions and estimands

Every state processed 112 hourly and 6,720 event-driven graphs. Train eligibility and exact sample IDs, run IDs, scheduled visit steps, source visits and labels were rejoined against the frozen sidecars. Station keys, horizon, mean and cohort size were independently checked against the frozen station tables for both views. Key and mask digests agree across all three states. All 645,547 eligible train issues and 591,661 station rows across both views per state were retained. Zero delays remain genuine observations.

| Family | Eligible issues | Visits | Runs | No eligible exact visit | Already observed | Target ≤ issue | Valid ETD clock |
|---|---|---|---|---|---|---|---|
| Hourly | 266623 | 123679 | 7604 | 103224 | 3865 | 3416 | 247779 |
| Event | 378924 | 138248 | 7617 | 123840 | 7470 | 34 | 357539 |

| Horizon | Issued per view | Boundary exclusions | Eligible actual | Unavailable actual | Eligible scheduled | Unavailable scheduled |
|---|---|---|---|---|---|---|
| 1 | 530320 | 0 | 98669 | 431651 | 98827 | 431493 |
| 2 | 525585 | 4735 | 98574 | 427011 | 98708 | 426877 |
| 3 | 520850 | 9470 | 98390 | 422460 | 98493 | 422357 |

Station H1, H2 and H3 cover the next three individual one-hour windows. Boundary exclusions count grid positions whose full interval falls outside the split. Unavailable station targets have no eligible observed mean. They are never replaced with zero. Scheduled-hour results are a separate sensitivity view of the same issued distributions.

Within each family and reported stratum a visit with n eligible issues contributes weight 1/n per issue. RMSE takes the square root after pooling squared errors. Issue summaries give each issue unit weight. Station horizons count eligible station-hours once within horizon. H0 in the CSV pools issue rows across horizons. The target_macro entries instead give equal mass to each distinct station-hour across repeated issues. Positive MAPE uses 100 × |error| / y only for y > 0. Empty groups retain zero counts. Undefined MAPE for all-zero groups is left blank. All recorded numerical checks passed.

## 3. Point forecasts

Train medians use integer reported minutes. Station medians retain the continuous scale and zero atom. Bias in the ledger is prediction minus observed. Counts below use issues for train rows, including repeated predictions of a visit.

| Task | Rows | Positive | Zeros | Positive units | Mean RMSE | Mean MAPE % | Median MAE | Median RMSE | Median MAPE % |
|---|---|---|---|---|---|---|---|---|---|
| Hourly | 266623 | 186478 | 80145 | 88284 | 23.9722 | 57.4873 | 9.1600 | 25.0633 | 49.4501 |
| Event | 378924 | 267422 | 111502 | 98113 | 23.5212 | 55.7119 | 8.9396 | 24.5993 | 49.1227 |
| H1 | 98669 | 74786 | 23883 | 74786 | 33.5660 | 87.5085 | 11.9409 | 33.1863 | 65.0855 |
| H2 | 98574 | 74735 | 23839 | 74735 | 43.9145 | 150.3853 | 19.0980 | 46.5826 | 86.9325 |
| H3 | 98390 | 74588 | 23802 | 74588 | 47.7858 | 187.9951 | 21.1511 | 49.3638 | 93.0799 |

### Scheduled visit position, lead and target delay

Each row reports three-seed average visit-weighted mean MAE, RMSE and coverage. Counts are issued observations before visit averaging. Negative scheduled leads can occur when the conditional schedule is already past and the realized eligible arrival is still ahead. No lead uses the observed outcome as a feature.

| Family | Stratum | Issues | Visits | MAE | RMSE | PICP |
|---|---|---|---|---|---|---|
| Hourly | horizon/1 | 91123 | 72523 | 7.9281 | 21.6906 | 0.9451 |
| Hourly | horizon/2 | 90213 | 70605 | 10.9078 | 27.8673 | 0.9389 |
| Hourly | horizon/3 | 85287 | 66657 | 13.3951 | 31.1133 | 0.9413 |
| Hourly | lead_bin/negative | 50148 | 38503 | 12.6799 | 30.5355 | 0.9348 |
| Hourly | lead_bin/0_to_lt60 | 105077 | 105077 | 9.5274 | 26.2984 | 0.9380 |
| Hourly | lead_bin/60_to_lt180 | 82886 | 56726 | 12.4242 | 32.4956 | 0.9385 |
| Hourly | lead_bin/ge180 | 28512 | 12734 | 18.7257 | 46.1559 | 0.9324 |
| Hourly | lead_bin/unknown | 0 | 0 | — | — | — |
| Hourly | severity/zero | 80145 | 35395 | 5.4623 | 13.0065 | 0.9899 |
| Hourly | severity/positive_lt30 | 106933 | 56103 | 6.0386 | 8.6095 | 0.9572 |
| Hourly | severity/30_to_lt60 | 35753 | 16852 | 12.3526 | 16.4261 | 0.8818 |
| Hourly | severity/60_to_lt180 | 30633 | 11723 | 21.3920 | 32.1872 | 0.8629 |
| Hourly | severity/ge180 | 13159 | 3606 | 49.5787 | 110.7377 | 0.8804 |
| Event | horizon/1 | 133544 | 133544 | 7.0217 | 19.0719 | 0.9477 |
| Event | horizon/2 | 126008 | 126008 | 9.5029 | 24.1739 | 0.9420 |
| Event | horizon/3 | 119372 | 119372 | 11.8370 | 28.6262 | 0.9421 |
| Event | lead_bin/negative | 57169 | 34580 | 9.0473 | 16.5472 | 0.9484 |
| Event | lead_bin/0_to_lt60 | 181830 | 107190 | 7.9299 | 19.1903 | 0.9386 |
| Event | lead_bin/60_to_lt180 | 115299 | 76158 | 11.0089 | 29.1415 | 0.9417 |
| Event | lead_bin/ge180 | 24626 | 17531 | 18.0541 | 44.3299 | 0.9369 |
| Event | lead_bin/unknown | 0 | 0 | — | — | — |
| Event | severity/zero | 111502 | 40135 | 5.6208 | 13.2674 | 0.9882 |
| Event | severity/positive_lt30 | 167732 | 63824 | 5.6551 | 7.9579 | 0.9581 |
| Event | severity/30_to_lt60 | 52132 | 18030 | 12.4161 | 16.5491 | 0.8740 |
| Event | severity/60_to_lt180 | 36680 | 12529 | 21.6275 | 33.0376 | 0.8544 |
| Event | severity/ge180 | 10878 | 3730 | 50.4663 | 111.9462 | 0.8706 |

The CSV includes each seed, both issue and visit aggregation, and positive-support denominators for all strata. At ≥180 minutes mean visit-weighted MAE reached 49.58 hourly and 50.47 event-driven minutes.

### Reported departure and unified dwell

RSTGCN does not provide independently verified physical departure or dwell supervision. The approved residual is zero. Reported departure uses the same distribution as arrival. Candidate ETD minus ETA equaled modeled dwell on valid nonterminal clocks within 10⁻⁶ minutes absolute tolerance. All eligible arrival rows also had matching reported departure labels on this release. Exact equality of the two masks on eligible rows and equality of their metrics were verified. The hourly and event arrival scores above therefore also describe reported departure. The separate departure strata in the CSV are redundant observations, providing no independent evidence of physical departure prediction accuracy.

## 4. Probabilistic performance

Three-seed averages. NLL is in natural log units. CRPS and MPIW are in minutes. PICP uses inclusive endpoints. Gap is observed coverage minus 0.90.

| Task | NLL | CRPS | PICP | MPIW | Gap |
|---|---|---|---|---|---|
| Hourly | 2.9735 | 6.8886 | 0.9451 | 41.1230 | 0.0451 |
| Event | 2.9427 | 6.7575 | 0.9441 | 39.1851 | 0.0441 |
| H1 | 3.2071 | 8.7924 | 0.9378 | 58.8303 | 0.0378 |
| H2 | 3.6159 | 14.0767 | 0.9543 | 91.9791 | 0.0543 |
| H3 | 3.7403 | 15.9021 | 0.9556 | 105.7516 | 0.0556 |

The reported train and departure law rounds the positive latent delay to integer minutes and includes the hurdle and first half-minute of continuous mass in the zero bin. Scoring used the existing FP64 log-bin likelihood and reported quantiles at 0.05, 0.50 and 0.95. Station NLL uses the zero atom or positive lognormal density in minutes. Density NLL is unit-dependent. Station intervals use continuous quantiles.

Discrete CRPS sums (S(k) − 1[k < y])² from integer k = 0, with S(k) = P(X ≥ k + 0.5). For K ≥ y the remaining sum is at most S(K) × E[Y], bounded using E[Y] ≤ q(exp(μ + σ²/2) + 0.5), with q the positive mixture probability. The per-row truncation budget was 10⁻⁵ minutes. Recomputing 1,026 rows per seed including maximum observed and predicted values with 10⁻⁸ tolerance changed scores by at most 0.00000209 minutes. For station CRPS the exact mixture identity is E|X − y| − ½E|X − X′|. The closed form uses the truncated lognormal first moment and the zero atom. Synthetic checks used independent quadrature and a 100,000-bin discrete reference.

Coverage exceeded nominal on average but fell to 88.05% hourly and 87.06% event-driven for visit-weighted delays ≥180 minutes. Outcome-conditioned differences are descriptive. The coverage figure uses issue weights. Marginal overcoverage cannot guarantee conditional reliability.

## 5. Severe-delay classification

The label is reported delay ≥60 minutes. The explicit sigmoid head and distribution-derived survival above 59.5 minutes both used probability ≥0.50. No finalized validation cutoff was located, so this rule was documented before test outcome access. No calibration was fitted. Ten equal-width bins include 1.0 in the last bin. ECE weights absolute bin calibration gaps by support. PR-AUC below uses step average precision. Trapezoidal PR area is also recorded. Table entries are visit-weighted averages over seeds.

| Family | Probability | Prevalence | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| Hourly | Explicit | 0.1239 | 0.9618 | 0.9031 | 0.7750 | 0.8341 | 0.9741 | 0.9123 | 0.0297 | 0.0054 |
| Hourly | Derived | 0.1239 | 0.9619 | 0.9295 | 0.7494 | 0.8298 | 0.9731 | 0.9129 | 0.0297 | 0.0059 |
| Event | Explicit | 0.1176 | 0.9636 | 0.9073 | 0.7690 | 0.8323 | 0.9724 | 0.9071 | 0.0288 | 0.0061 |
| Event | Derived | 0.1176 | 0.9634 | 0.9345 | 0.7408 | 0.8264 | 0.9720 | 0.9086 | 0.0287 | 0.0056 |

Integer confusion counts below are issue-weighted. Thresholded agreement and absolute probability differences use visit weights.

| Family | Seed | TN | FP | FN | TP | Decision agreement | Mean probability gap (absolute) |
|---|---|---|---|---|---|---|---|
| Hourly | 42 | 220294 | 2537 | 12445 | 31347 | 0.9920 | 0.0135 |
| Hourly | 123 | 220075 | 2756 | 12187 | 31605 | 0.9928 | 0.0123 |
| Hourly | 2026 | 219147 | 3684 | 11924 | 31868 | 0.9896 | 0.0164 |
| Event | 42 | 328282 | 3084 | 11269 | 36289 | 0.9919 | 0.0132 |
| Event | 123 | 327970 | 3396 | 10890 | 36668 | 0.9931 | 0.0120 |
| Event | 2026 | 326724 | 4642 | 10595 | 36963 | 0.9897 | 0.0161 |

## 6. Hierarchical consistency

Only complete cohorts with reconciled unique members and valid source rows enter discrepancy calculations. Partial and unmatched groups remain eligible station targets when their station labels are available. The CSV retains their support, sizes, average observed delay, point errors and interval coverage separately. The table reports three-seed means for complete groups. Mean discrepancy is direct station mean minus the average latent train mean. Absolute variance differences use min². Log gaps use log(1 + variance).

| View | H | Complete | Partial | Unmatched | Complete share | Signed mean | Abs mean | Abs variance | Abs log gap |
|---|---|---|---|---|---|---|---|---|---|
| actual | 1 | 75595 | 8036 | 15038 | 0.7661 | -1.2048 | 9.1226 | 5133.7306 | 0.9015 |
| actual | 2 | 36451 | 13982 | 48141 | 0.3698 | -0.5698 | 18.4401 | 8778.1410 | 1.5876 |
| actual | 3 | 12925 | 12069 | 73396 | 0.1314 | 0.2578 | 25.5418 | 12703.6348 | 1.8276 |
| scheduled | 1 | 62362 | 11601 | 24864 | 0.6310 | 3.2651 | 11.5667 | 4167.5572 | 0.9133 |
| scheduled | 2 | 25759 | 14642 | 58307 | 0.2610 | 7.7817 | 14.1284 | 5337.5516 | 1.4118 |
| scheduled | 3 | 8982 | 10618 | 78893 | 0.0912 | 12.5885 | 18.5735 | 7926.4518 | 1.7683 |

| Actual horizon | Cohort | Count | Abs mean gap | Station MAE | PICP | Mean Huber | Log-variance Huber |
|---|---|---|---|---|---|---|---|
| 1 | singleton | 56255 | 8.0702 | 10.7509 | 0.9364 | 0.0507 | 0.4049 |
| 1 | multi | 19340 | 12.1840 | 13.2610 | 0.9627 | 0.0812 | 1.0040 |
| 2 | singleton | 27734 | 18.1792 | 22.6400 | 0.9565 | 0.0632 | 1.0042 |
| 2 | multi | 8717 | 19.2702 | 21.5310 | 0.9718 | 0.0640 | 1.6875 |
| 3 | singleton | 10533 | 25.6864 | 32.9213 | 0.9472 | 0.0700 | 1.2731 |
| 3 | multi | 2392 | 24.9048 | 28.4631 | 0.9627 | 0.0659 | 1.8655 |

The train aggregate uses equicorrelation 0.10 and the approved variance of the equally weighted mean. The hierarchy score uses the uncertainty-normalized mean Huber term plus 0.10 times the log-variance Huber term. Within horizon the denominator is the number of eligible complete station-hours. The pooled target-macro sensitivity reweights complete repeated groups by inverse multiplicity. Actual-view complete support falls from 76.6% at H1 to 13.1% at H3. The gaps cannot be extrapolated to the unmatched population. No test gradients, consistency-removal experiments or additional training were run.

## 7. Paired uncertainty and seed sensitivity

The 2,000 bootstrap replicates use NumPy RNG seed 15042. Run resampling shares candidate-run draws across seeds, tasks and families. All visits and repeated issues in a run remain together. For station and hierarchy, contiguous calendar blocks are shared across seeds, stations, horizons and views. The window spans only five calendar dates and three aligned 48-hour blocks including partial boundaries. Reported temporal SDs are sensitivity measures. No 95% temporal interval is claimed. The station-stratified files retain aligned station, view and horizon keys.

The following 95% percentile intervals describe paired visit-weighted MAE differences in minutes, conditional on these checkpoints and the run resampling assumption. They omit between-training-run and shared temporal dependence. These are not significance tests or estimates of deployment performance.

| Task | Contrast | Run clusters | Bootstrap SD | 2.5% | 97.5% |
|---|---|---|---|---|---|
| run/event_driven/arrival | 123-42 | 7617 | 0.0169 | -0.0285 | 0.0382 |
| run/event_driven/arrival | 2026-42 | 7617 | 0.0191 | 0.8581 | 0.9323 |
| run/event_driven/arrival | 2026-123 | 7617 | 0.0206 | 0.8489 | 0.9296 |
| run/hourly_joint/arrival | 123-42 | 7604 | 0.0195 | -0.1448 | -0.0685 |
| run/hourly_joint/arrival | 2026-42 | 7604 | 0.0219 | 0.8732 | 0.9592 |
| run/hourly_joint/arrival | 2026-123 | 7604 | 0.0237 | 0.9759 | 1.0699 |

The complete uncertainty file covers primary errors, NLL, CRPS, coverage, explicit Brier and complete-group discrepancies where applicable. Nonlinear ranking metrics are descriptive. Cross-seed SD, range and seed-specific values are recorded separately for all consolidated metrics. No seed was excluded. The accepted [SHGT diagnostic](task15c_gradient_diagnostics.md) identified high backward amplification in seed 2026. Three selected states cannot establish that this caused any held-out difference.

## 8. Runtime and resources

One Quadro P5000, physical graph batch one, FP32 model and FP64 likelihood. Each selected model contained 2,171,943 trainable parameters with four retained heads in evaluation mode under inference_mode. No optimizer initialization, parameter updates or backpropagation. The evaluator used a process-local 1,536-snapshot and 640-station-hour cache, shared query indices and serial seed order 42, 123, 2026.

| Measure | 42 | 123 | 2026 | Mean | Sample SD | Min | Max |
|---|---|---|---|---|---|---|---|
| Prep median ms | 125.4895 | 125.4895 | 125.4895 | 125.4895 | 0.0000 | 125.4895 | 125.4895 |
| Prep P95 ms | 147.4756 | 147.4756 | 147.4756 | 147.4756 | 0.0000 | 147.4756 | 147.4756 |
| Transfer median ms | 17.9615 | 17.9615 | 17.9615 | 17.9615 | 0.0000 | 17.9615 | 17.9615 |
| Transfer P95 ms | 22.4708 | 22.4708 | 22.4708 | 22.4708 | 0.0000 | 22.4708 | 22.4708 |
| Model median ms | 113.2406 | 109.6677 | 107.9943 | 110.3009 | 2.6798 | 107.9943 | 113.2406 |
| Model P95 ms | 124.5681 | 118.9384 | 114.4873 | 119.3312 | 5.0519 | 114.4873 | 124.5681 |
| End-to-end median ms | 262.0282 | 258.1571 | 256.1252 | 258.7702 | 2.9989 | 256.1252 | 262.0282 |
| End-to-end P95 ms | 289.2837 | 283.9088 | 280.6144 | 284.6023 | 4.3761 | 280.6144 | 289.2837 |
| Model graphs/s | 8.7589 | 9.0462 | 9.2143 | 9.0065 | 0.2303 | 8.7589 | 9.2143 |
| End-to-end graphs/s | 3.6671 | 3.7224 | 3.7497 | 3.7131 | 0.0421 | 3.6671 | 3.7497 |
| Checkpoint bytes | 26372715.0000 | 26372075.0000 | 26371947.0000 | 26372245.6667 | 411.4624 | 26371947.0000 | 26372715.0000 |

Each graph was prepared and transferred once. Per-seed end-to-end latency adds that shared preparation and transfer to its synchronized forward, distribution transfer, output checks and candidate timing. It excludes other seeds, label joins, offline scoring and writes. Throughput is count divided by summed time. Timings include cold calls. Fixed ordering, caching and unrelated workstation load can affect small differences. Hourly and event end-to-end median latencies averaged 726.7 and 258.5 ms. See timing strata for graph sizes, edge and query counts and P95s.

The full shared pass including setup, label alignment and prediction writes took 3634.95 seconds (1.880 unique graphs/s or 5.639 model forwards/s). Setup accounted for 1.55 seconds. Primary offline scoring and resampling took 102.29 seconds separately. Peak shared allocation was 371.58 MiB, reserved 508.00 MiB and peak evaluation process RAM 5.82 GiB. These high-water marks cover all three resident models.

## 9. Integrity, reproduction and handoff

Both attachments were identical. The accepted gradient audit and bounded diagnostics remain in force. Synthetic metric tests and a bounded training check on cutoffs 11580 and 13301 with all selected states preceded test execution. The regression suite passed 234 tests, including five evaluation tests, with one existing PyTorch deprecation warning. The full held-out pass ran once with no observed numerical failures or skipped graphs. Fingerprints of all six production checkpoints, all 35 physical and logical tables, five raw files and supporting release pins passed before and after. Only best.pt tensors were loaded for inference. Frozen release SHA-256 is `309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27`.

| Production checkpoint | SHA-256 before and after |
|---|---|
| seed42/best.pt | `993bc25d8c2c28ca12fc21be9d55c4b08e630915956125e0c3fd009034273e70` |
| seed42/latest.pt | `b5a5a4dee66694fe5b7156325002f4458d47da7b9229c23e57573c04cc5cf454` |
| seed123/best.pt | `39148029a4859ffc05a4fbf1c6813c2b7510f34bcda98f34c78c22c18532529b` |
| seed123/latest.pt | `c312a96cecfbbaf64db4da7334c37b460467a9469a85b24f45d47cd5b722ed21` |
| seed2026/best.pt | `813784f75c11dedd0525a0a3c30d7fdd8ce5835e180052d81901a97633c77673` |
| seed2026/latest.pt | `20f87b4798a7bd7605ac10ff453f005a4bdafd82a49ec49bb7ea35dc86bae383` |

Run from F:\DH-STGN. These commands document the completed run. The evaluator refuses an existing split directory. Reproducing inference requires a fresh output workspace. Offline scoring and figure generation can use the retained ledgers.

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

Each figure is available as a 240 dpi PNG and a vector SVG. The numerical ledgers retain all rows, including tails outside displayed histogram ranges.

| Figure | Raster | Vector |
|---|---|---|
| 01 observed | [PNG](task15d_figures/01_observed.png) | [SVG](task15d_figures/01_observed.svg) |
| 02 error | [PNG](task15d_figures/02_error.png) | [SVG](task15d_figures/02_error.svg) |
| 03 residual | [PNG](task15d_figures/03_residual.png) | [SVG](task15d_figures/03_residual.svg) |
| 04 station | [PNG](task15d_figures/04_station.png) | [SVG](task15d_figures/04_station.svg) |
| 05 seeds | [PNG](task15d_figures/05_seeds.png) | [SVG](task15d_figures/05_seeds.svg) |
| 06 intervals | [PNG](task15d_figures/06_intervals.png) | [SVG](task15d_figures/06_intervals.svg) |
| 07 coverage | [PNG](task15d_figures/07_coverage.png) | [SVG](task15d_figures/07_coverage.svg) |
| 08 confusion | [PNG](task15d_figures/08_confusion.png) | [SVG](task15d_figures/08_confusion.svg) |
| 09 roc pr | [PNG](task15d_figures/09_roc_pr.png) | [SVG](task15d_figures/09_roc_pr.svg) |
| 10 reliability | [PNG](task15d_figures/10_reliability.png) | [SVG](task15d_figures/10_reliability.svg) |
| 11 hierarchy | [PNG](task15d_figures/11_hierarchy.png) | [SVG](task15d_figures/11_hierarchy.svg) |
| 12 latency | [PNG](task15d_figures/12_latency.png) | [SVG](task15d_figures/12_latency.svg) |

**Stop for scientific review.** No next task, baseline, ablation, retraining or deployment decision is authorized by this report.
