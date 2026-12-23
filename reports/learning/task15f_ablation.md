# Task 15F · Ablation study

PASS for review of matched comparisons. Task 15G remains on hold.
![MAE change](task15f_change.svg)

Mean ± sample SD in minutes across seeds 42, 123 and 2026. Positive changes indicate higher error. The composite weights each train family by 1/4 and each station horizon by 1/6.

| Model | Hourly | Event | H1 | H2 | H3 | Composite |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 9.4587 ± 0.5621 | 9.1835 ± 0.5151 | 12.3103 ± 0.7302 | 20.6069 ± 0.7216 | 24.3192 ± 0.3032 | 14.2000 ± 0.5465 |
| A1 | 9.5985 ± 0.0910 | 9.2129 ± 0.1162 | 14.3105 ± 0.1437 | 20.7054 ± 0.1217 | 23.9553 ± 0.2149 | 14.5314 ± 0.0894 |
| A3 | 9.3468 ± 0.5423 | 9.0803 ± 0.4441 | 12.0496 ± 0.7540 | 20.4239 ± 0.7991 | 24.1034 ± 0.5393 | 14.0363 ± 0.5899 |
| A8 | 9.7204 ± 0.5031 | 9.3969 ± 0.5092 | 12.7315 ± 1.1437 | 20.6703 ± 1.4581 | 24.4869 ± 1.3180 | 14.4275 ± 0.8935 |
| A9 | 9.6868 ± 0.7470 | 9.3562 ± 0.6388 | 12.7598 ± 0.7085 | 21.1188 ± 0.5591 | 24.4718 ± 0.0821 | 14.4858 ± 0.5663 |
| A10 | 12.7400 ± 2.4451 | 12.2050 ± 1.7617 | 15.3003 ± 0.9586 | 22.2765 ± 1.3708 | 25.9305 ± 1.7945 | 16.8208 ± 0.5944 |

## Interpretation

A1 removes edge conditioning jointly in SHGT and hierarchical attention. Scheduled query features remain. The smallest and largest primary changes were H3 (-1.496%) and H1 (+16.248%). Composite change was +2.334%.

A3 retains the causal dilated tanh filters and irregular branch while removing the gate. The smallest and largest primary changes were H1 (-2.118%) and H3 (-0.888%). Composite change was -1.153%.

A8 jointly disables both hierarchical directions while retaining SHGT. The smallest and largest primary changes were H2 (+0.308%) and H1 (+3.421%). Composite change was +1.602%.

A9 removes the hierarchical penalty by setting its coefficient to zero. The smallest and largest primary changes were H3 (+0.627%) and H1 (+3.651%). Composite change was +2.013%.

A10 retains probabilistic training and all heads. It jointly removes variance matching and uncertainty scaling from the consistency penalty using fixed one-minute Huber scaling. The smallest and largest primary changes were H3 (+6.626%) and Hourly (+34.690%). Composite change was +18.457%.

These grouped changes cannot isolate every mechanism. No significance or causal claim follows. Departure duplicates arrival under unified dwell on the eligible subset. Paired differences use variant minus A0 with 2,000 shared run or target-hour block draws, RNG 15042, conditional on three seeds. Five daily and three 48-hour blocks support sensitivity SD only.

## Resources and validation

| Run | Trainable | Selected / last | Validation MAE | Fit session h | Peak allocated / reserved MiB | Forward median ms |
|---|---:|---:|---:|---:|---:|---:|
| A1 / 42 | 2111239 | 23 / 31 | 14.24633 | 10.762 | 1685.9 / 1906.0 | 111.88 |
| A1 / 123 | 2111239 | 45 / 50 | 14.16215 | 19.386 | 1685.9 / 1906.0 | 108.42 |
| A1 / 2026 | 2111239 | 27 / 35 | 14.12130 | 15.119 | 1685.9 / 1906.0 | 107.10 |
| A3 / 42 | 1876263 | 20 / 28 | 13.42863 | 12.917 | 1543.8 / 1906.0 | 102.67 |
| A3 / 123 | 1876263 | 35 / 43 | 13.49696 | 21.692 | 1543.8 / 1906.0 | 99.67 |
| A3 / 2026 | 1876263 | 9 / 17 | 14.42957 | 9.260 | 1543.8 / 1906.0 | 97.92 |
| A8 / 42 | 1999011 | 20 / 28 | 13.04924 | 16.274 | 1665.7 / 1906.0 | 105.41 |
| A8 / 123 | 1999011 | 10 / 18 | 14.47873 | 6.010 | 1664.0 / 1850.0 | 102.36 |
| A8 / 2026 | 1999011 | 7 / 15 | 14.82925 | 5.236 | 1664.0 / 1850.0 | 100.80 |
| A9 / 42 | 2171943 | 20 / 28 | 13.90146 | 10.750 | 1693.8 / 1874.0 | 112.02 |
| A9 / 123 | 2171943 | 15 / 23 | 14.03230 | 9.493 | 1693.8 / 1874.0 | 108.70 |
| A9 / 2026 | 2171943 | 10 / 18 | 14.90246 | 7.782 | 1693.8 / 1874.0 | 107.30 |
| A10 / 42 | 2171943 | 4 / 12 | 16.45271 | 5.403 | 1693.8 / 1874.0 | 112.14 |
| A10 / 123 | 2171943 | 2 / 10 | 15.82519 | 4.628 | 1693.8 / 1874.0 | 108.77 |
| A10 / 2026 | 2171943 | 3 / 11 | 16.24957 | 5.189 | 1693.8 / 1874.0 | 107.55 |

Session times exclude priming and prior interrupted sessions. The [training log](task15f_training.csv) separates update wall time and validation. All selected and terminal states passed fingerprint checks. The frozen release and original six production states matched the pilot. A0 uses saved Task 15D predictions only.

[Metrics](task15f_metrics.csv) include per-seed values, sample SD, A0 contrasts, point errors, NLL, CRPS, 90% PICP (covered), MPIW (width), severe F1 and PR-AUC, complete-cohort hierarchy discrepancies and latency. Blank entries denote undefined metrics. [Paired resampling](task15f_paired.csv) uses the Task 15D metric subset. See [commands and design](task15f_plan.md).

## Scientific review notes

A3 had lower composite MAE in each matched seed and lower mean MAE across all five tasks. Its paired mean hourly and event MAE differences had conditional run-bootstrap 95% intervals of −0.127 to −0.098 and −0.116 to −0.091 minutes. Hourly severe F1 was slightly lower. These results give no consistent support for a gating advantage on this split. Keep A0 fixed to avoid test-driven selection.

A1 improved H3 and hourly CRPS despite worse H1 and composite MAE. A8 improved composite MAE for seed 42 only. A9 increased composite error for all seeds and increased H1 mean and variance discrepancies. These patterns are specific to the selected checkpoints and short observation window.

**A10 interpretation matters.** Seeds 42, 123 and 2026 selected epochs 4, 2 and 3. Only seed 42 selected a state trained with a nonzero consistency weight (0.02). All three fits continued beyond warmup. The observed gap includes the effects of early selection and training trajectory. It cannot quantify a standalone effect of variance matching, uncertainty scaling or probabilistic prediction. The hierarchy combined_loss field in evaluation uses the common A0 diagnostic formula. The training log hierarchy column is the variant-specific raw term before weighting.

### Supporting results

Three-seed means for hourly arrival and severe predictions, with absolute station H1 discrepancies on complete cohorts. PICP is a fraction for the nominal 90% interval. Width and mean discrepancy are in minutes, variance discrepancy in minutes squared.

| Model | RMSE | MAPE % | CRPS | NLL | PICP | MPIW | F1 | PR-AUC | Mean gap | Variance gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | 23.9722 | 57.4873 | 6.8886 | 2.9735 | 0.9451 | 41.1230 | 0.8341 | 0.9123 | 9.1226 | 5133.7306 |
| A1 | 24.1958 | 61.6290 | 6.8230 | 2.9557 | 0.9423 | 40.5700 | 0.8296 | 0.9108 | 11.5697 | 5287.3334 |
| A3 | 23.8856 | 56.9223 | 6.8175 | 2.9600 | 0.9422 | 39.4187 | 0.8338 | 0.9136 | 8.7679 | 4771.4833 |
| A8 | 24.3011 | 61.0794 | 7.0369 | 2.9933 | 0.9486 | 42.7250 | 0.8296 | 0.9091 | 9.6142 | 4552.3386 |
| A9 | 24.2933 | 60.0508 | 6.9780 | 2.9852 | 0.9433 | 41.3857 | 0.8315 | 0.9097 | 9.9234 | 6584.2129 |
| A10 | 32.5613 | 70.3101 | 9.0125 | 3.1607 | 0.9513 | 50.7947 | 0.8072 | 0.8861 | 9.3311 | 2619.0298 |

### Execution audit

367 epochs, 70,831 retained updates, 283,324 training and 1,208,898 validation graphs. 14 patience stops. A1 seed 123 reached epoch 50. Completed fit sessions totaled 159.90 hours and evaluation passes 5.01 hours. The RAM guard stopped A8 seed 123 after one update. The verified step-zero state was restored in a fresh process. One update was replayed and counted once. Session totals exclude downtime and the interrupted attempt. All 30 ablation state hashes, update ranges, finite logged objectives, gradient norms, clipping, hierarchy schedules, validation counts and selections passed reconciliation. The full regression suite passed 243 tests with one TorchScript deprecation warning.
