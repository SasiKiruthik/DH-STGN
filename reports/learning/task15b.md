# DH-STGN · Seed 42 production training · Task 15B

**PASS for Task 15C review.** The approved early stop ended the run after epoch 28. Select [best.pt](../../artifacts/checkpoints/production/seed42/best.pt) from **epoch 20**, with composite validation MAE **13.619717025305498 minutes**. No further seed-42 training is recommended. The last checkpoint retains the stopping condition. No other seed, baseline, ablation or held-out evaluation ran.

[Learning curves](task15b_curves.svg) · [Epoch CSV](task15b_epochs.csv) · [Structured measurements](task15b_measurements.json) · [Accepted first epoch](task15a.md)

## Resume and protocol

14 December 2026, F:\DH-STGN, base 9f8ed39 plus the accepted local implementation. The epoch-one checkpoint was verified and preserved as epoch01.pt. Its SHA-256 was 3b41eb8bf1140e0d301ae4702a53b0802efd0dcdc9865c4342f48167d65958ce. The existing CLI restored model and AdamW state, RNGs, sampler rotation, scheduler, best score 19.134342172016193 and zero stale epochs at step 193. No fresh training run was initialized.

The CLI counts further boundaries. The following historical command allowed 49 more epochs from the end of epoch 1, up to 9,457 more updates under the original 9,650-update schedule. Do not repeat it against the stopped checkpoint.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.train_dhstgn --run seed42 --seed 42 --resume --epochs 49 --prime --batch-size 1 --checkpoint-every 10
```

The audit reproduced every sampled cutoff in order, four graphs per update, two per family, 193 updates per epoch. Batch one, primed station cache, asynchronous preparation, four CPU threads, zero DataLoader workers, FP32 model and existing FP64 likelihoods were retained. No source or configuration changes were made to the training implementation. All 5,404 rates and coefficient sets matched the accepted schedule. LR reached 0.0003 at step 386, then followed cosine decay to 0.000147378964 at step 5,404. The hierarchy weight was zero through epoch 3, then 0.02, 0.04, 0.06, 0.08 and 0.10 from epoch 8. No independent departure loss was introduced.

## Selection and trajectory

Each epoch included 54 hourly and 3,240 event validation graphs. Support was constant at 41,181 hourly visits (82,099 issues), 47,109 event visits (128,136 issues), and 37,321 / 37,318 / 37,298 actual-hour station rows. Visit MAE averages absolute errors within visit before averaging visits. The composite is (hourly + event)/4 + (H1 + H2 + H3)/6. All scores reconciled. Lower is better. Earlier epochs win ties. All MAEs are in minutes.

| Epoch | Mean loss | Hourly | Event | H1 | H2 | H3 | Composite | Best epoch | Stale |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8.0016 | 13.2132 | 13.1376 | 21.1422 | 26.2054 | 27.9323 | 19.1343 | 1 | 0 |
| 2 | 7.1000 | 10.8609 | 10.4776 | 17.1335 | 23.5733 | 26.6471 | 16.5602 | 2 | 0 |
| 3 | 6.8547 | 11.2669 | 10.6831 | 16.2685 | 24.8435 | 28.8831 | 17.1533 | 2 | 1 |
| 4 | 6.7835 | 9.9470 | 9.4410 | 16.4824 | 25.4863 | 29.0892 | 16.6900 | 2 | 2 |
| 5 | 6.7136 | 10.0202 | 9.4893 | 14.9601 | 22.4059 | 25.4093 | 15.3399 | 5 | 0 |
| 6 | 6.7347 | 10.0065 | 9.4329 | 14.5882 | 23.3520 | 27.1034 | 15.7004 | 5 | 1 |
| 7 | 6.7319 | 9.9156 | 9.5482 | 14.3842 | 22.5920 | 26.2857 | 15.4096 | 5 | 2 |
| 8 | 6.6529 | 10.4090 | 9.8265 | 15.7212 | 22.7633 | 26.0964 | 15.8224 | 5 | 3 |
| 9 | 6.5779 | 9.0031 | 8.7224 | 13.9951 | 21.2839 | 24.8792 | 14.4577 | 9 | 0 |
| 10 | 6.5935 | 9.2821 | 8.9178 | 13.9803 | 22.5276 | 26.0900 | 14.9830 | 9 | 1 |
| 11 | 6.4875 | 9.0770 | 8.8488 | 13.4573 | 21.7561 | 25.5362 | 14.6064 | 9 | 2 |
| 12 | 6.5617 | 8.8073 | 8.5358 | 12.3709 | 20.4913 | 24.2689 | 13.8576 | 12 | 0 |
| 13 | 6.4865 | 9.0320 | 8.7162 | 13.4766 | 21.6812 | 25.2371 | 14.5028 | 12 | 1 |
| 14 | 6.4852 | 8.7407 | 8.5509 | 12.9821 | 22.1557 | 26.2723 | 14.5579 | 12 | 2 |
| 15 | 6.5441 | 8.8484 | 8.7433 | 13.6295 | 21.6628 | 25.3724 | 14.5087 | 12 | 3 |
| 16 | 6.4429 | 9.0406 | 8.7802 | 13.1652 | 22.1565 | 25.9139 | 14.6611 | 12 | 4 |
| 17 | 6.4447 | 8.4826 | 8.2885 | 13.3152 | 20.1320 | 23.3769 | 13.6635 | 17 | 0 |
| 18 | 6.4751 | 8.6880 | 8.4958 | 13.3500 | 21.6568 | 25.2250 | 14.3346 | 17 | 1 |
| 19 | 6.3646 | 8.3878 | 8.1459 | 12.6575 | 21.1539 | 24.6857 | 13.8830 | 17 | 2 |
| 20 | 6.3717 | 8.2728 | 8.0343 | 13.0413 | 20.4399 | 23.7764 | 13.6197 | 20 | 0 |
| 21 | 6.4479 | 8.4444 | 8.2040 | 12.7670 | 20.4097 | 23.6605 | 13.6350 | 20 | 1 |
| 22 | 6.3847 | 8.3522 | 8.1296 | 12.9721 | 20.8434 | 24.7464 | 13.8808 | 20 | 2 |
| 23 | 6.4046 | 8.3523 | 8.1484 | 13.2663 | 20.3522 | 23.8163 | 13.6976 | 20 | 3 |
| 24 | 6.3941 | 8.2821 | 8.1163 | 12.8591 | 21.1300 | 25.0956 | 13.9471 | 20 | 4 |
| 25 | 6.3334 | 8.3946 | 8.1463 | 12.6670 | 20.6940 | 24.5295 | 13.7836 | 20 | 5 |
| 26 | 6.3960 | 8.3763 | 8.1820 | 12.8554 | 20.9161 | 24.5548 | 13.8606 | 20 | 6 |
| 27 | 6.3596 | 8.5093 | 8.3296 | 13.3982 | 20.2995 | 23.5998 | 13.7593 | 20 | 7 |
| 28 | 6.3935 | 8.5028 | 8.3198 | 12.6099 | 20.8542 | 24.6373 | 13.8892 | 20 | 8 |

The composite fell 28.82% from epoch 1 to epoch 20. H2 and H3 both reached their individual minima at epoch 17, 20.1320 and 23.3769. At epoch 20 they increased by 0.3079 and 0.3995 minutes from those minima, while hourly, event and H1 improved enough to lower the composite by 0.04374 minutes. H1 alone was lowest at epoch 12. There was no per-head checkpoint mixing. Epochs 21–28 failed to improve the composite. Training loss was lowest at epoch 25, illustrating why the validation criterion mattered.

![All validation components, composite, objective terms, gradient norm and LR](task15b_curves.svg)

## Training objectives

The rows below are means across updates before task coefficients. The total in the previous table includes coefficients. Departure was exactly zero throughout. Hierarchy was measured even during the zero-weight warmup.

| Epoch | Arrival | Station | Severe BCE | Hierarchy | Severe agreement | Mean pre-clip norm | Updates clipped |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.758058 | 4.042655 | 0.396278 | 0.080624 | 0.054867 | 1.769451 | 176 |
| 2 | 3.253654 | 3.773970 | 0.144565 | 0.147271 | 0.002686 | 2.971781 | 193 |
| 3 | 3.089635 | 3.698824 | 0.132212 | 0.147886 | 0.002370 | 3.628467 | 193 |
| 4 | 3.063544 | 3.654266 | 0.125174 | 0.147079 | 0.002376 | 3.762673 | 193 |
| 5 | 3.024878 | 3.622021 | 0.121543 | 0.144908 | 0.002283 | 4.322515 | 193 |
| 6 | 3.063504 | 3.602770 | 0.119619 | 0.142525 | 0.002163 | 4.559585 | 193 |
| 7 | 3.076751 | 3.583806 | 0.119994 | 0.141097 | 0.001955 | 4.299154 | 193 |
| 8 | 3.011291 | 3.569088 | 0.117007 | 0.139438 | 0.001747 | 3.888335 | 193 |
| 9 | 2.953313 | 3.554255 | 0.113107 | 0.137148 | 0.001664 | 4.234948 | 193 |
| 10 | 2.977454 | 3.544416 | 0.115892 | 0.135714 | 0.001569 | 4.468406 | 193 |
| 11 | 2.886142 | 3.534148 | 0.106647 | 0.137690 | 0.001498 | 4.424412 | 193 |
| 12 | 2.967695 | 3.526527 | 0.107418 | 0.137296 | 0.001405 | 4.506514 | 193 |
| 13 | 2.902741 | 3.516302 | 0.107658 | 0.135594 | 0.001309 | 4.497543 | 193 |
| 14 | 2.908705 | 3.510173 | 0.104831 | 0.138816 | 0.001449 | 4.911865 | 193 |
| 15 | 2.971265 | 3.504964 | 0.107762 | 0.138812 | 0.001323 | 5.239159 | 193 |
| 16 | 2.875667 | 3.499541 | 0.107347 | 0.139747 | 0.001287 | 4.985352 | 193 |
| 17 | 2.885815 | 3.492892 | 0.103989 | 0.139727 | 0.001235 | 5.477521 | 193 |
| 18 | 2.921131 | 3.486234 | 0.107667 | 0.138110 | 0.001307 | 5.362990 | 193 |
| 19 | 2.816007 | 3.482899 | 0.103941 | 0.136646 | 0.001338 | 5.319707 | 193 |
| 20 | 2.829135 | 3.477946 | 0.101585 | 0.137972 | 0.001180 | 5.820142 | 193 |
| 21 | 2.908258 | 3.472810 | 0.105666 | 0.139430 | 0.001214 | 5.847726 | 193 |
| 22 | 2.852245 | 3.467663 | 0.101822 | 0.138317 | 0.001265 | 6.139363 | 193 |
| 23 | 2.873967 | 3.463801 | 0.105724 | 0.139080 | 0.001216 | 6.440354 | 193 |
| 24 | 2.869536 | 3.460214 | 0.100397 | 0.140630 | 0.001209 | 6.539741 | 193 |
| 25 | 2.814281 | 3.456471 | 0.096755 | 0.142602 | 0.001188 | 7.193093 | 193 |
| 26 | 2.876336 | 3.452867 | 0.105561 | 0.139412 | 0.001241 | 7.324372 | 193 |
| 27 | 2.845433 | 3.450219 | 0.099741 | 0.140375 | 0.001182 | 7.530910 | 193 |
| 28 | 2.882163 | 3.447001 | 0.100493 | 0.140727 | 0.001223 | 7.155778 | 193 |

No nonfinite failure was recorded. Clipping occurred on 5,387 of 5,404 updates (99.69%), including every update after epoch one. Maximum raw norm was 49.2974. The observed post-clip norms matched the unit threshold within 1e-5. Frequent clipping and rising mean raw norms warrant documentation in subsequent analyses. No threshold or learning-rate adjustment was made.

## Duration and resources

| Scope | Training | Full validation | Epoch wall time with finalization |
|---|---:|---:|---:|
| Resume only, epochs 2–28 | 4:30:09.77 | 4:53:28.27 | 9:23:52.57 |
| Seed 42, epochs 1–28 | 4:39:43.99 | 5:04:11.30 | 9:44:10.60 |

Times are h:mm:ss. Totals sum logged epoch windows, excluding the gap between authorizations, process launch and preflight. Priming added 100.48 seconds across both processes. The mean epoch was 20.86 minutes. 21,616 training graphs ran at 1.288 graphs/s and 92,232 validation executions at 5.053 graphs/s. Validation took 52.1% of active epoch time.

On the Quadro P5000, 6,900 telemetry samples recorded 45.05% mean utilization and 70°C maximum, with no sampling errors. Peak CUDA allocated/reserved memory was 1,695.51 / 1,908 MiB. Peak process working set was 9.51 GiB. Minimum sampled available RAM was 35.92 GiB. Resumed-process cache hit rates were 91.18% for historical snapshots and 99.84% for station data including priming. The per-epoch CSV includes phase durations, clipping, learning rates, validation and objective metrics, temperature and utilization.

## Integrity and recovery

Both full frozen verifications matched all five sources, 35 physical and logical Parquet tables, architecture, configs, metadata, manifests and five pinned reports. The release SHA-256 remained 309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27. The monitoring log recorded 602 atomic writes with CRC and hash evidence, including every ten-update boundary. Both final files passed independent SHA-256 verification, ZIP CRC checks and read-only Production.resume loads. Model and optimizer tensors were finite. No optimizer update followed verification.

| Checkpoint | Epoch / update | Stale | SHA-256 |
|---|---|---:|---|
| [best.pt](../../artifacts/checkpoints/production/seed42/best.pt) | 20 / 3860 | 0 | `993bc25d8c2c28ca12fc21be9d55c4b08e630915956125e0c3fd009034273e70` |
| [latest.pt](../../artifacts/checkpoints/production/seed42/latest.pt) | 28 / 5404 | 8 | `b5a5a4dee66694fe5b7156325002f4458d47da7b9229c23e57573c04cc5cf454` |

Latest restores the terminal state and the approved early-stopping guard prevents further updates. Best is the selected validation checkpoint. Do not restart from best to bypass patience. Detailed local records are [progress](../../artifacts/checkpoints/production/seed42/progress.jsonl), [GPU](../../artifacts/checkpoints/production/seed42/gpu.jsonl) and [checkpoints](../../artifacts/checkpoints/production/seed42/checkpoints.jsonl). The measurements include their hashes. The earlier Task 15A audit expects epoch-one files, so use scripts/audit15b.py for this completed run.

## Task 15C recommendation

Preserve the selected checkpoint and proceed to the next separately authorized replication under the locked protocol. Track H2/H3 and clipping across seeds. These are validation results for a single retrospective seed. Strict historical availability, independent physical departure evidence, generalization, calibration and comparative performance remain unresolved. No Task 15C work has started.
