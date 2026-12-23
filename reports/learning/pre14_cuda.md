# DH-STGN pre-Task 14 CUDA feasibility · 14 December 2026

**PASS for proceeding to Task 14 after separate approval.** Checkpoint 9f8ed39. The production model completed forward, objective and backward passes at both real training cutoffs and in a mixed batch. No training or optimizer steps occurred.

## Recovery and environment

Both authorized YAML files passed their exact pinned SHA-256 checks before either write and again after LF restoration. Git blobs matched the index for all five pinned configurations. A guarded index refresh cleared stale size records. No staged differences. PROGRESS.md retained its earlier entry. The verifier passed before and after profiling for dhstgn-data-rstgcn-v1, including the architecture, five raw sources, configurations, upstream manifests and metadata, five validation reports and 35 physical and logical Parquet fingerprints (4 + 14 + 17). No additional pinned mismatches. Release manifest SHA-256 was 309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27 both times.

Python 3.12.10 in .venv, PyTorch 2.14.0+cu126, PyG 2.8.1, driver 582.78, Quadro P5000 SM 6.1 with 16 GiB, Xeon W-2133 and 63.7 GiB RAM. pip check found no broken requirements. Seven fixture setup errors in the sandbox prevented the first pytest run from completing successfully. The full rerun with a fresh temporary directory passed 204 tests in 18.94 s with TorchScript deprecation and pytest cache permission warnings.

## Model and objective evidence

2,171,943 unique trainable parameters matched Task 13 exactly. Seed 2026, evaluation mode with CUDA autograd, four CPU threads, FP32 model, production FP64 likelihoods, full epoch-8 loss coefficients solely for diagnosis. No mixed precision or compilation. Inputs, histories, queries, supervision tensors, model parameters and buffers, predictions, objective tensors and populated gradients were checked for CUDA placement. Identifiers and CPU alignment work remain on the host.

| Component | CUDA result |
|---|---|
| Input representation, edge encoder and SHGT | Finite nonzero gradients in each group |
| Recent, daily and weekly gated TCN branches and irregular event encoder | Finite nonzero gradients in each branch |
| Spatial-temporal fusion and bottom-up and top-down hierarchical fusion | Finite nonzero gradients in each direction and fusion group |
| Arrival, station and severe heads | Finite predictions and nonzero gradients when supervised |
| Departure and unified dwell | Shared arrival distribution, zero residual and zero independent parameters. Departure delay equaled arrival delay. Valid ETD equaled ETA plus dwell for 3,808 hourly and 189 event queries |
| Probability-aware hierarchy | 1,263 complete hourly groups, normalized term 0.01596153 |
| Severe agreement | Nonzero on both snapshots, normalized terms 0.07130595 and 0.23665417 |

| Minute | Train / station queries | Eligible arrival / station | Total objective, first repetition |
|---|---:|---:|---:|
| 11580 hourly | 3,938 / 14,205 | 3,037 / 2,246 | 5.177709 |
| 14821 event | 198 / 0 | 169 / 0 | 5.689726 |
| Combined | 4,136 / 14,205 | 3,206 / 2,246 | 10.867435 |

Event-only station and hierarchy terms were zero by design. Independent departure loss was zero throughout. All checked predictions, objectives and computed gradients were finite. Gradient checks cover combined loss routes, not separate derivative comparisons per loss.

## Numerical checks

Identical copied weights and CPU evaluation references. FP32 sparse sums and nonlinear transforms can differ in reduction order. Elementwise relative tolerance 1e-4 and absolute tolerance 2e-5 allowed small rounding differences near zero. Derived minute values used 0.001 minute absolute tolerance for clock addition and transformed moments. Across nine passes the maximum absolute differences were 3.28e-7 for distribution parameters, 1.20e-7 for severe probability, 1.15e-5 min for departure delay, 6.11e-5 min for ETA/ETD and 7.17e-8 for total objective, rounded upward. All passed.

Separate double-precision stress checks used reported minutes 0, 1, 60, 10000, 1000000 and station minutes 0, 0.001, 0.5, 59.5, 10000.25. Log likelihoods and raw-score gradients were finite. Maximum absolute CPU/CUDA difference was 3.576e-7. The combined absolute and relative test (both 1e-8) passed, allowing magnitude-dependent error in tail derivatives while retaining tight near-zero checks.

## Synchronized wall time in milliseconds

One CPU preparation per snapshot. Total includes loader setup and reconciliation. Histories were reused for three executions per case. GPU columns are medians of three synchronized wall times including host overhead. The first hourly forward took 391.452 ms. Batch collation took 23.925 ms excluding forecast assembly.

| Case | Graph | History | Query | Labels | Total prep | Transfer | Forward | Objective | Backward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hourly | 354.704 | 2119.279 | 107.765 | 265.731 | 3782.462 | 26.364 | 153.257 | 111.312 | 376.113 |
| Event | 321.969 | 2240.741 | 12.032 | 101.473 | 3625.133 | 20.797 | 152.975 | 13.749 | 371.460 |
| Both | reused | reused | reused | reused | reused | 44.905 | 261.470 | 109.595 | 704.489 |

## Memory in MiB

| Case | Peak allocated | Peak reserved | Minimum free after backward | Cumulative peak process working set |
|---|---:|---:|---:|---:|
| Hourly | 1616.07 | 1838 | 13486 | 4511.13 |
| Event | 1527.53 | 1756 | 13568 | 4991.96 |
| Both | 3115.25 | 3376 | 11948 | 5021.43 |

Batch two ran only after 15,274 MiB free exceeded both measured reservation peaks plus 2,048 MiB (5,642 MiB total). Free memory is sampled, not a continuous minimum. RAM includes the CPU reference and inventory. The training-only weight inventory took 1,031 ms once.

## Recommendation and limits

History preparation dominates. Backward is the largest median GPU stage. Profile history reuse and host alignment before increasing parallelism, preserving as-of-time isolation. Start with one graph, four accumulation steps (two hourly and two event), four CPU threads, zero loader workers and existing precision. Consider paired batches after measuring optimizer-state and training-mode peaks. These two cutoffs and short runs do not bound all graphs, sustained throughput, training memory, convergence, accuracy or comparative performance.

The isolated script is scripts/pre14_cuda.py. The local per-pass evidence is reports/learning/pre14_cuda.log. Commands are in PROGRESS.md.
