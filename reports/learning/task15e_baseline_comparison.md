# Task 15E · Essential baseline comparison

**PASS for scientific review of the four task-adapted comparisons.** Task 15D is accepted. No DH-STGN inference or fitting was repeated. Task 15F remains on hold.

DH-STGN had lower three-seed mean MAE and RMSE across all 33 matched comparisons per metric. Against GAT-LSTM-GRU-MoE its pooled MAE fell by 6.77% hourly and 5.57% event-driven. Positive-target MAPE instead rose by 1.96% and 4.53%. GAT had lower MAPE in seven of eight train strata. Percentage errors give small positive delays more influence. These summaries alone cannot identify which cases caused the reversal.

Against RSTGCN the station MAE reduction narrowed from 45.66% at H1 to 19.01% at H2 and 6.88% at H3. The short station test window limits generalization. These are comparisons of fixed implementations on one split. No significance or author-model superiority claim follows.

![Matched mean absolute errors](task15e_mae.svg)

Whiskers show sample SD for three seeds. History means Historical Mean. GAT mixture denotes the adapted GAT-LSTM-GRU-MoE. Both statistical methods are deterministic.

## Matched errors

Each cell gives the model mean ± sample SD where applicable. Brackets give DH-STGN improvement in percent, computed as 100 × (baseline − DH) / baseline. A negative value favors the baseline. MAE and RMSE use minutes. MAPE uses positive targets only and is in percent. Pooled train results weight each visit equally within each family, redistributing weight over its issues. Steps recompute weights within each step. Station results use actual-hour targets. Counts are issued rows / scoring units / positive units.

| Task | Counts | Error | DH-STGN | Historical Mean | Persistence | Applicable neural baseline |
|---|---|---|---|---|---|---|
| Hourly pooled | 266623/123679/88284 | MAE | 9.459 ± 0.562 | 30.187 [+68.67%] | 11.889 [+20.44%] | 10.146 ± 0.025 [+6.77%] |
| Hourly pooled | 266623/123679/88284 | RMSE | 23.972 ± 0.600 | 64.842 [+63.03%] | 28.573 [+16.10%] | 25.945 ± 0.087 [+7.60%] |
| Hourly pooled | 266623/123679/88284 | MAPE | 57.487 ± 6.545 | 167.386 [+65.66%] | 76.418 [+24.77%] | 56.383 ± 0.246 [-1.96%] |
| Hourly H1 | 91123/72523/51154 | MAE | 7.928 ± 0.516 | 32.894 [+75.90%] | 10.087 [+21.40%] | 8.406 ± 0.037 [+5.69%] |
| Hourly H1 | 91123/72523/51154 | RMSE | 21.691 ± 0.575 | 71.147 [+69.51%] | 25.788 [+15.89%] | 22.716 ± 0.111 [+4.52%] |
| Hourly H1 | 91123/72523/51154 | MAPE | 46.400 ± 5.214 | 168.226 [+72.42%] | 66.571 [+30.30%] | 48.177 ± 0.145 [+3.69%] |
| Hourly H2 | 90213/70605/49808 | MAE | 10.908 ± 0.537 | 34.365 [+68.26%] | 13.533 [+19.40%] | 12.043 ± 0.050 [+9.42%] |
| Hourly H2 | 90213/70605/49808 | RMSE | 27.867 ± 0.511 | 72.411 [+61.51%] | 32.067 [+13.10%] | 30.542 ± 0.140 [+8.76%] |
| Hourly H2 | 90213/70605/49808 | MAPE | 59.944 ± 6.180 | 179.421 [+66.59%] | 81.738 [+26.66%] | 59.277 ± 0.264 [-1.13%] |
| Hourly H3 | 85287/66657/46440 | MAE | 13.395 ± 0.619 | 35.328 [+62.08%] | 16.147 [+17.04%] | 14.548 ± 0.062 [+7.92%] |
| Hourly H3 | 85287/66657/46440 | RMSE | 31.113 ± 0.644 | 73.259 [+57.53%] | 35.746 [+12.96%] | 34.383 ± 0.159 [+9.51%] |
| Hourly H3 | 85287/66657/46440 | MAPE | 70.133 ± 7.638 | 181.969 [+61.46%] | 90.434 [+22.45%] | 64.607 ± 0.896 [-8.55%] |
| Event pooled | 378924/138248/98113 | MAE | 9.183 ± 0.515 | 28.541 [+67.82%] | 10.755 [+14.61%] | 9.726 ± 0.022 [+5.57%] |
| Event pooled | 378924/138248/98113 | RMSE | 23.521 ± 0.381 | 62.760 [+62.52%] | 26.304 [+10.58%] | 25.225 ± 0.034 [+6.75%] |
| Event pooled | 378924/138248/98113 | MAPE | 55.712 ± 6.020 | 159.329 [+65.03%] | 72.400 [+23.05%] | 53.297 ± 0.442 [-4.53%] |
| Event H1 | 133544/133544/95000 | MAE | 7.022 ± 0.521 | 28.771 [+75.59%] | 7.965 [+11.84%] | 7.456 ± 0.004 [+5.83%] |
| Event H1 | 133544/133544/95000 | RMSE | 19.072 ± 0.321 | 63.265 [+69.85%] | 21.360 [+10.71%] | 20.565 ± 0.020 [+7.26%] |
| Event H1 | 133544/133544/95000 | MAPE | 43.351 ± 5.146 | 151.680 [+71.42%] | 56.484 [+23.25%] | 42.517 ± 0.463 [-1.96%] |
| Event H2 | 126008/126008/89078 | MAE | 9.503 ± 0.513 | 29.641 [+67.94%] | 11.338 [+16.19%] | 10.133 ± 0.034 [+6.22%] |
| Event H2 | 126008/126008/89078 | RMSE | 24.174 ± 0.416 | 64.478 [+62.51%] | 27.145 [+10.95%] | 25.990 ± 0.057 [+6.99%] |
| Event H2 | 126008/126008/89078 | MAPE | 54.707 ± 5.525 | 153.552 [+64.37%] | 74.292 [+26.36%] | 53.852 ± 0.383 [-1.59%] |
| Event H3 | 119372/119372/83344 | MAE | 11.837 ± 0.543 | 30.359 [+61.01%] | 14.036 [+15.67%] | 12.461 ± 0.037 [+5.01%] |
| Event H3 | 119372/119372/83344 | RMSE | 28.626 ± 0.459 | 65.541 [+56.32%] | 31.936 [+10.36%] | 30.584 ± 0.044 [+6.40%] |
| Event H3 | 119372/119372/83344 | MAPE | 64.570 ± 6.271 | 154.991 [+58.34%] | 85.502 [+24.48%] | 61.161 ± 0.456 [-5.57%] |
| Station H1 | 98669/98669/74786 | MAE | 12.310 ± 0.730 | 27.194 [+54.73%] | 34.002 [+63.80%] | 22.654 ± 0.256 [+45.66%] |
| Station H1 | 98669/98669/74786 | RMSE | 33.566 ± 0.838 | 49.938 [+32.79%] | 72.333 [+53.59%] | 44.753 ± 0.038 [+25.00%] |
| Station H1 | 98669/98669/74786 | MAPE | 87.508 ± 6.145 | 230.146 [+61.98%] | 259.849 [+66.32%] | 154.293 ± 7.123 [+43.28%] |
| Station H2 | 98574/98574/74735 | MAE | 20.607 ± 0.722 | 27.200 [+24.24%] | 34.447 [+40.18%] | 25.443 ± 0.174 [+19.01%] |
| Station H2 | 98574/98574/74735 | RMSE | 43.914 ± 0.623 | 49.953 [+12.09%] | 72.372 [+39.32%] | 48.671 ± 0.037 [+9.77%] |
| Station H2 | 98574/98574/74735 | MAPE | 150.385 ± 6.700 | 229.939 [+34.60%] | 263.200 [+42.86%] | 199.314 ± 1.200 [+24.55%] |
| Station H3 | 98390/98390/74588 | MAE | 24.319 ± 0.303 | 27.211 [+10.63%] | 34.808 [+30.13%] | 26.115 ± 0.225 [+6.88%] |
| Station H3 | 98390/98390/74588 | RMSE | 47.786 ± 0.420 | 49.981 [+4.39%] | 72.993 [+34.53%] | 49.255 ± 0.009 [+2.98%] |
| Station H3 | 98390/98390/74588 | MAPE | 187.995 ± 3.066 | 229.616 [+18.13%] | 276.190 [+31.93%] | 210.600 ± 4.641 [+10.73%] |

[Per-seed scores and improvements](task15e_metrics.csv) include all three metrics for 42, 123 and 2026. Horizon 0 means pooled. [Structured evidence](task15e_baseline_comparison.json) includes resources, pilots, checkpoint SHA-256 and integrity records.

## Paired differences

Differences are baseline minus DH-STGN, averaging seed-specific metrics after scoring. Shared resamples keep predictions paired. The [full table](task15e_paired.csv) includes 2,000 draws with seed 15042 from the union of 7,617 runs, including 7,604 hourly runs. Percentile intervals condition on the fitted seeds. For station targets only five 24-hour blocks and three 48-hour blocks were available. Report resampling SD as sensitivity only and suppress interval bounds. These draws do not add independent days.

| Task | Model | MAE gap (min) | Cluster | SD | 95% interval |
|---|---|---:|---|---:|---|
| Hourly  | Historical Mean | 20.728 | run | 0.626 | 19.516 to 22.043 |
| Hourly  | Persistence | 2.431 | run | 0.046 | 2.338 to 2.525 |
| Hourly  | GAT-LSTM-GRU-MoE | 0.687 | run | 0.036 | 0.614 to 0.757 |
| Event  | Historical Mean | 19.358 | run | 0.624 | 18.182 to 20.659 |
| Event  | Persistence | 1.572 | run | 0.037 | 1.498 to 1.646 |
| Event  | GAT-LSTM-GRU-MoE | 0.542 | run | 0.029 | 0.485 to 0.600 |
| Station 1 | Historical Mean | 14.884 | 24 | 0.918 | N/A |
| Station 1 | Persistence | 21.692 | 24 | 0.797 | N/A |
| Station 1 | RSTGCN | 10.343 | 24 | 0.527 | N/A |
| Station 1 | Historical Mean | 14.884 | 48 | 1.369 | N/A |
| Station 1 | Persistence | 21.692 | 48 | 1.156 | N/A |
| Station 1 | RSTGCN | 10.343 | 48 | 0.763 | N/A |
| Station 2 | Historical Mean | 6.593 | 24 | 0.631 | N/A |
| Station 2 | Persistence | 13.841 | 24 | 0.497 | N/A |
| Station 2 | RSTGCN | 4.837 | 24 | 0.465 | N/A |
| Station 2 | Historical Mean | 6.593 | 48 | 0.964 | N/A |
| Station 2 | Persistence | 13.841 | 48 | 0.782 | N/A |
| Station 2 | RSTGCN | 4.837 | 48 | 0.725 | N/A |
| Station 3 | Historical Mean | 2.892 | 24 | 0.475 | N/A |
| Station 3 | Persistence | 10.489 | 24 | 0.241 | N/A |
| Station 3 | RSTGCN | 1.795 | 24 | 0.373 | N/A |
| Station 3 | Historical Mean | 2.892 | 48 | 0.723 | N/A |
| Station 3 | Persistence | 10.489 | 48 | 0.363 | N/A |
| Station 3 | RSTGCN | 1.795 | 48 | 0.575 | N/A |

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
|---|---:|---:|---:|---:|
| RSTGCN | 89,344 | 20.61 | 216.6 / 230.0 | 19.12 |
| GAT-LSTM-GRU-MoE | 307,824 | 24.08 | 790.7 / 1090.0 | 67.48 |

| Run | Selected / last | Validation MAE | Train / validation s | Fit GPU allocated / reserved MiB | Peak RAM GiB | Test GPU allocated / reserved MiB |
|---|---:|---:|---:|---:|---:|---:|
| RSTGCN42 | 12 / 20 | 24.2585 | 155.3 / 6.5 | 255.7 / 262.0 | 2.03 | 190.8 / 202.0 |
| RSTGCN123 | 23 / 31 | 24.2153 | 238.4 / 9.8 | 255.7 / 262.0 | 2.03 | 190.8 / 202.0 |
| RSTGCN2026 | 13 / 21 | 23.9364 | 161.5 / 6.7 | 255.7 / 262.0 | 2.03 | 190.8 / 202.0 |
| GAT-LSTM-GRU-MoE42 | 50 / 50 | 8.9710 | 604.9 / 942.0 | 793.1 / 1094.0 | 3.49 | 357.1 / 618.0 |
| GAT-LSTM-GRU-MoE123 | 50 / 50 | 8.9948 | 578.2 / 925.6 | 793.1 / 1094.0 | 3.63 | 357.1 / 618.0 |
| GAT-LSTM-GRU-MoE2026 | 50 / 50 | 8.9798 | 570.6 / 921.2 | 793.1 / 1094.0 | 3.65 | 357.1 / 618.0 |

Fit wall time including overhead was 584.14 s for RSTGCN and 4,565.12 s for GAT. Held-out neural passes took 4.55 and 308.26 s respectively across seeds. Statistical models use zero trainable parameters and CPU only. CPU times cover indexed lookup after constructing priors and history. GPU times cover synchronized forward calls. Prepared times include local staging. These workloads differ in outputs, graph size and preprocessing.

| Run | Family | Calls | Median ms | P95 ms | Prepared median ms |
|---|---|---:|---:|---:|---:|
| RSTGCN42 | Station | 112 | 5.5595 | 7.1810 | 5.6901 |
| RSTGCN123 | Station | 112 | 5.6669 | 7.9377 | 5.8022 |
| RSTGCN2026 | Station | 112 | 5.6145 | 9.3004 | 5.7481 |
| GAT-LSTM-GRU-MoE42 | Event | 6720 | 7.1419 | 7.8061 | 14.6581 |
| GAT-LSTM-GRU-MoE42 | Hourly | 112 | 7.4428 | 8.1302 | 15.1862 |
| GAT-LSTM-GRU-MoE123 | Event | 6720 | 7.1422 | 7.7483 | 14.6410 |
| GAT-LSTM-GRU-MoE123 | Hourly | 112 | 7.3287 | 7.9016 | 15.0402 |
| GAT-LSTM-GRU-MoE2026 | Event | 6720 | 7.0900 | 7.7464 | 14.6007 |
| GAT-LSTM-GRU-MoE2026 | Hourly | 112 | 7.3400 | 7.8604 | 15.1462 |
| Historical Mean | Event | 6720 | 0.0921 | 0.1584 | 0.0921 |
| Historical Mean | Hourly | 112 | 3.9247 | 4.8906 | 3.9247 |
| Historical Mean | Station | 112 | 3.1929 | 3.5992 | 3.1929 |
| Persistence | Event | 6720 | 0.0061 | 0.0097 | 0.0061 |
| Persistence | Hourly | 112 | 0.0518 | 0.0686 | 0.0518 |
| Persistence | Station | 112 | 0.0323 | 0.0421 | 0.0323 |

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
