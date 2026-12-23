# DH-STGN · Final learning and prediction results

**PASS for scientific review and release freeze.** Task 15F is accepted with its limitations. A0 remains the original production architecture. No application state was selected.

All tables summarize the same three fixed seeds (42, 123, 2026) with sample SD using divisor two. Historical Mean and Persistence are deterministic. The [long table](task15g_tables.csv) includes individual scores, paired references and denominators. [Figures](task15g_figures.md) · [Interface and reproduction](task15g_interface.md) · [Integrity](task15g_integrity.json).

## Delay prediction

Use the predictive mean. Times are minutes. Each eligible visit has unit weight within its family and step, split over eligible issues. Pooled scores recompute weights. Station targets are actual-hour station means. RMSE takes the root after pooling squared errors. MAPE includes positive targets only. Counts show issued observations, scoring units and positive units.

| Target | Rows / units / positive | MAE | RMSE | MAPE % |
|---|---|---|---|---|
| Hourly | 266,623 / 123,679 / 88,284 | 9.4587 ± 0.5621 | 23.9722 ± 0.6004 | 57.4873 ± 6.5447 |
| Hourly visit 1 | 91,123 / 72,523 / 51,154 | 7.9281 ± 0.5164 | 21.6906 ± 0.5755 | 46.3996 ± 5.2142 |
| Hourly visit 2 | 90,213 / 70,605 / 49,808 | 10.9078 ± 0.5367 | 27.8673 ± 0.5115 | 59.9444 ± 6.1800 |
| Hourly visit 3 | 85,287 / 66,657 / 46,440 | 13.3951 ± 0.6190 | 31.1133 ± 0.6442 | 70.1331 ± 7.6383 |
| Hourly departure | 266,623 / 123,679 / 88,284 | 9.4587 ± 0.5621 | 23.9722 ± 0.6004 | 57.4873 ± 6.5447 |
| Event | 378,924 / 138,248 / 98,113 | 9.1835 ± 0.5151 | 23.5212 ± 0.3810 | 55.7119 ± 6.0203 |
| Event visit 1 | 133,544 / 133,544 / 95,000 | 7.0217 ± 0.5206 | 19.0719 ± 0.3214 | 43.3508 ± 5.1462 |
| Event visit 2 | 126,008 / 126,008 / 89,078 | 9.5029 ± 0.5133 | 24.1739 ± 0.4162 | 54.7072 ± 5.5249 |
| Event visit 3 | 119,372 / 119,372 / 83,344 | 11.8370 ± 0.5433 | 28.6262 ± 0.4592 | 64.5699 ± 6.2711 |
| Event departure | 378,924 / 138,248 / 98,113 | 9.1835 ± 0.5151 | 23.5212 ± 0.3810 | 55.7119 ± 6.0203 |
| H1 | 98,669 / 98,669 / 74,786 | 12.3103 ± 0.7302 | 33.5660 ± 0.8381 | 87.5085 ± 6.1455 |
| H2 | 98,574 / 98,574 / 74,735 | 20.6069 ± 0.7216 | 43.9145 ± 0.6227 | 150.3853 ± 6.6996 |
| H3 | 98,390 / 98,390 / 74,588 | 24.3192 ± 0.3032 | 47.7858 ± 0.4197 | 187.9951 ± 3.0657 |

**Composite MAE 14.199969 ± 0.546546 minutes.** Each train family contributes 1/4 and each station horizon 1/6. The Task 15D opening SD of 0.5466 differs from the seed calculation, which rounds to 0.5465 at four decimals as in its table. Departure duplicates eligible arrival observations and adds no independent support.

## Distribution and calibration

Central 90% intervals use reported train quantiles and continuous station quantiles. PICP is a fraction. MPIW and CRPS are in minutes. NLL uses natural logs and distinct discrete and continuous observation models. Compare within target type.

| Target | CRPS | NLL | PICP | MPIW |
|---|---|---|---|---|
| Hourly | 6.8886 ± 0.2204 | 2.9735 ± 0.0385 | 0.9451 ± 0.0043 | 41.1230 ± 2.8174 |
| Hourly visit 1 | 5.9250 ± 0.2167 | 2.8483 ± 0.0395 | 0.9451 ± 0.0043 | 35.7888 ± 2.4689 |
| Hourly visit 2 | 8.0930 ± 0.1944 | 3.0808 ± 0.0300 | 0.9389 ± 0.0045 | 45.3831 ± 2.9248 |
| Hourly visit 3 | 9.8286 ± 0.2060 | 3.2031 ± 0.0265 | 0.9413 ± 0.0055 | 55.4917 ± 3.7739 |
| Event | 6.7575 ± 0.2059 | 2.9427 ± 0.0410 | 0.9441 ± 0.0042 | 39.1851 ± 2.3611 |
| Event visit 1 | 5.2462 ± 0.2127 | 2.7681 ± 0.0481 | 0.9477 ± 0.0036 | 31.6878 ± 2.1277 |
| Event visit 2 | 7.0333 ± 0.2074 | 2.9783 ± 0.0395 | 0.9420 ± 0.0036 | 40.2728 ± 2.3267 |
| Event visit 3 | 8.6800 ± 0.2141 | 3.1150 ± 0.0348 | 0.9421 ± 0.0047 | 49.0629 ± 2.8194 |
| H1 | 8.7924 ± 0.5254 | 3.2071 ± 0.0478 | 0.9378 ± 0.0071 | 58.8303 ± 2.6858 |
| H2 | 14.0767 ± 0.4729 | 3.6159 ± 0.0354 | 0.9543 ± 0.0054 | 91.9791 ± 2.1731 |
| H3 | 15.9021 ± 0.1986 | 3.7403 ± 0.0172 | 0.9556 ± 0.0028 | 105.7516 ± 0.8682 |

## Severe arrival delay

Positive at 60 minutes or above. Decisions use 0.5. PR-AUC is average precision. ECE uses ten probability bins. Counts and visit weights match the pooled train rows. [Reliability bins](task15d_reliability.csv).

| Family / score | Prevalence | F1 | PR-AUC | ROC-AUC | Brier | ECE |
|---|---|---|---|---|---|---|
| hourly_joint / direct | 0.1239 ± 0.0000 | 0.8341 ± 0.0045 | 0.9123 ± 0.0065 | 0.9741 ± 0.0023 | 0.0297 ± 0.0013 | 0.0054 ± 0.0003 |
| hourly_joint / distribution | 0.1239 ± 0.0000 | 0.8298 ± 0.0055 | 0.9129 ± 0.0057 | 0.9731 ± 0.0023 | 0.0297 ± 0.0010 | 0.0059 ± 0.0012 |
| event_driven / direct | 0.1176 ± 0.0000 | 0.8323 ± 0.0041 | 0.9071 ± 0.0063 | 0.9724 ± 0.0026 | 0.0288 ± 0.0011 | 0.0061 ± 0.0012 |
| event_driven / distribution | 0.1176 ± 0.0000 | 0.8264 ± 0.0045 | 0.9086 ± 0.0056 | 0.9720 ± 0.0023 | 0.0287 ± 0.0008 | 0.0056 ± 0.0006 |

## Hierarchical agreement

Absolute discrepancies compare station and aggregate train moments for complete realized cohorts only. Fractions use all eligible station targets at the same horizon. These are internal discrepancies, not target errors.

| Horizon | Complete | Fraction | Mean gap (min) | Variance gap (min²) | Log variance gap |
|---|---|---|---|---|---|
| 1 | 75595 | 0.7661 ± 0.0000 | 9.1226 ± 0.5744 | 5133.7306 ± 868.9722 | 0.9015 ± 0.0123 |
| 2 | 36451 | 0.3698 ± 0.0000 | 18.4401 ± 0.9743 | 8778.1410 ± 477.3973 | 1.5876 ± 0.0246 |
| 3 | 12925 | 0.1314 ± 0.0000 | 25.5418 ± 1.1132 | 12703.6348 ± 1843.5517 | 1.8276 ± 0.0458 |

## Matched baselines

Each bracket gives 100 × (baseline − A0) / baseline using seed means. Positive favors A0. Same counts as above. GAT-LSTM-GRU-MoE covers trains and RSTGCN covers stations. Unsupported heads are N/A. [Adaptation details](task15e_baseline_comparison.md).

| Task | Baseline | MAE [Δ%] | RMSE [Δ%] | MAPE % [Δ%] |
|---|---|---|---|---|
| Hourly | Historical Mean | 30.1865 [+68.67%] | 64.8420 [+63.03%] | 167.3858 [+65.66%] |
| Hourly | Persistence | 11.8893 [+20.44%] | 28.5734 [+16.10%] | 76.4181 [+24.77%] |
| Hourly | GAT-LSTM-GRU-MoE | 10.1461 ± 0.0246 [+6.77%] | 25.9448 ± 0.0874 [+7.60%] | 56.3835 ± 0.2460 [-1.96%] |
| Event | Historical Mean | 28.5411 [+67.82%] | 62.7596 [+62.52%] | 159.3293 [+65.03%] |
| Event | Persistence | 10.7550 [+14.61%] | 26.3043 [+10.58%] | 72.3998 [+23.05%] |
| Event | GAT-LSTM-GRU-MoE | 9.7256 ± 0.0218 [+5.57%] | 25.2249 ± 0.0343 [+6.75%] | 53.2975 ± 0.4423 [-4.53%] |
| H1 | Historical Mean | 27.1942 [+54.73%] | 49.9384 [+32.79%] | 230.1459 [+61.98%] |
| H1 | Persistence | 34.0020 [+63.80%] | 72.3326 [+53.59%] | 259.8486 [+66.32%] |
| H1 | RSTGCN | 22.6535 ± 0.2557 [+45.66%] | 44.7533 ± 0.0384 [+25.00%] | 154.2933 ± 7.1226 [+43.28%] |
| H2 | Historical Mean | 27.2003 [+24.24%] | 49.9528 [+12.09%] | 229.9387 [+34.60%] |
| H2 | Persistence | 34.4475 [+40.18%] | 72.3717 [+39.32%] | 263.2003 [+42.86%] |
| H2 | RSTGCN | 25.4434 ± 0.1738 [+19.01%] | 48.6705 ± 0.0366 [+9.77%] | 199.3142 ± 1.2001 [+24.55%] |
| H3 | Historical Mean | 27.2112 [+10.63%] | 49.9812 [+4.39%] | 229.6161 [+18.13%] |
| H3 | Persistence | 34.8080 [+30.13%] | 72.9931 [+34.53%] | 276.1895 [+31.93%] |
| H3 | RSTGCN | 26.1147 ± 0.2253 [+6.88%] | 49.2553 ± 0.0087 [+2.98%] | 210.6002 ± 4.6411 [+10.73%] |

A0 reduced MAE and RMSE against the evaluated adaptations. The largest primary MAE reduction against a neural comparator was station H1. GAT achieved lower pooled MAPE in both train families. See [matched paired estimates](task15e_paired.csv).

## Selected ablations

Percent change is 100 × (variant − A0) / A0. Negative favors the variant. The same eligible samples and three validation-selected seeds apply throughout.

| Model | Hourly | Event | H1 | H2 | H3 | Composite | Δ % |
|---|---|---|---|---|---|---|---|
| A0 | 9.4587 ± 0.5621 | 9.1835 ± 0.5151 | 12.3103 ± 0.7302 | 20.6069 ± 0.7216 | 24.3192 ± 0.3032 | 14.2000 ± 0.5465 | +0.000 |
| A1 | 9.5985 ± 0.0910 | 9.2129 ± 0.1162 | 14.3105 ± 0.1437 | 20.7054 ± 0.1217 | 23.9553 ± 0.2149 | 14.5314 ± 0.0894 | +2.334 |
| A3 | 9.3468 ± 0.5423 | 9.0803 ± 0.4441 | 12.0496 ± 0.7540 | 20.4239 ± 0.7991 | 24.1034 ± 0.5393 | 14.0363 ± 0.5899 | -1.153 |
| A8 | 9.7204 ± 0.5031 | 9.3969 ± 0.5092 | 12.7315 ± 1.1437 | 20.6703 ± 1.4581 | 24.4869 ± 1.3180 | 14.4275 ± 0.8935 | +1.602 |
| A9 | 9.6868 ± 0.7470 | 9.3562 ± 0.6388 | 12.7598 ± 0.7085 | 21.1188 ± 0.5591 | 24.4718 ± 0.0821 | 14.4858 ± 0.5663 | +2.013 |
| A10 | 12.7400 ± 2.4451 | 12.2050 ± 1.7617 | 15.3003 ± 0.9586 | 22.2765 ± 1.3708 | 25.9305 ± 1.7945 | 16.8208 ± 0.5944 | +18.457 |

A1 supports edge conditioning particularly at H1, with lower H3 error after removal. A3 improved composite MAE in all three matched seeds. Temporal gating superiority is unestablished. A8 supports bidirectional exchange on average. A9 supports consistency regularization across all seeds. A10 deteriorated substantially. Its selected epochs were 4, 2 and 3 in seed order, with only the first exposed to nonzero fixed-scale regularization. No test-driven substitution is warranted.

## Sampling uncertainty

These are 95% percentile intervals for paired train MAE differences in minutes from 2,000 shared run-cluster draws, averaging fitted seed metrics. The sign follows the named subtraction. Sample SD above instead measures variation across seeds. [A0 intervals](task15d_uncertainty.csv) · [Ablation sensitivity](task15f_paired.csv).

| Contrast | Family | Run clusters | Lower | Upper |
|---|---|---|---|---|
| GAT adaptation − A0 | hourly_joint | 7604 | +0.6140 | +0.7568 |
| GAT adaptation − A0 | event_driven | 7617 | +0.4846 | +0.6000 |
| A1 − A0 | event_driven | 7617 | +0.0030 | +0.0571 |
| A1 − A0 | hourly_joint | 7604 | +0.1076 | +0.1747 |
| A3 − A0 | event_driven | 7617 | -0.1158 | -0.0908 |
| A3 − A0 | hourly_joint | 7604 | -0.1268 | -0.0979 |
| A8 − A0 | event_driven | 7617 | +0.1915 | +0.2339 |
| A8 − A0 | hourly_joint | 7604 | +0.2390 | +0.2833 |
| A9 − A0 | event_driven | 7617 | +0.1557 | +0.1904 |
| A9 − A0 | hourly_joint | 7604 | +0.2059 | +0.2506 |
| A10 − A0 | event_driven | 7617 | +2.7901 | +3.2626 |
| A10 − A0 | hourly_joint | 7604 | +3.0200 | +3.5519 |

## Computation

A0 has 2,171,943 trainable parameters. The Quadro P5000 evaluation shared preparation across three resident states. These are per-seed timing summaries across 6,832 graphs per seed. End-to-end includes preparation, transfer, forward and output processing. Offline scoring is excluded.

| Scope | Forward median ms | End-to-end median ms | P95 ms | Graphs/s |
|---|---|---|---|---|
| all | 110.3009 ± 2.6798 | 258.7702 ± 2.9989 | 284.6023 ± 4.3761 | 3.7131 ± 0.0421 |
| hourly_joint | 110.4763 ± 2.8375 | 726.6802 ± 2.5777 | 1303.7485 ± 6.4473 | 1.1531 ± 0.0115 |
| event_driven | 110.2978 ± 2.6774 | 258.4971 ± 2.9712 | 281.3969 ± 4.1778 | 3.8558 ± 0.0441 |

Shared peak VRAM was 371.58 MiB allocated and 508.00 MiB reserved. The full pass took 3634.95 seconds. [Baseline resources](task15e_baseline_comparison.md) and [ablation resources](task15f_ablation.md) use different workloads and timing boundaries.

## Limits on interpretation

- This September 2024 retrospective RSTGCN benchmark covers 26 September 08:00 to 1 October 00:00 exclusive. Strictly verified historical as-of eligibility was zero. Reconstructed dates, candidate clocks, retrospective cohorts and incomplete linkage constrain interpretation.
- Reported departure labels duplicate eligible arrivals. Unified dwell fixes extra dwell at zero on this dataset. No independent physical departure or dwell accuracy is established.
- Both research baselines are documented adaptations. Author-equivalent implementation and direct comparisons with published scores were unavailable.
- Matched diagnostics localized stronger seed-2026 backward amplification around the second SHGT attention residual. Its origin and any causal connection with error remain unresolved.
- Run resampling conditions on the fitted states. Five daily and three 48-hour blocks support station sensitivity summaries only. Neither three seeds nor more resamples establish temporal independence or statistical significance.
- A1 and A8 group mechanisms. A10 jointly removes variance matching and uncertainty scaling from consistency. Two selected states precede its nonzero weight. All four prediction heads remain active.
- No live deployment accuracy, external generalization or novelty claim follows. Preserve A0. No application checkpoint or ensemble has been selected.

[SHGT investigation](task15c_gradient_diagnostics.md) · [Task 15D](task15d_evaluation.md) · [Task 15E](task15e_baseline_comparison.md) · [Task 15F](task15f_ablation.md). Stop for review before Module 3.
