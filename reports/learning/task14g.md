# Task 14G · Department performance and readiness handoff

14 December 2026 · 9f8ed39 plus accepted local Task 14 files · **PASS for Task 15 authorization review**. No production run was launched. Separate authorization is required. [Measurements](task14g_measurements.json) include the CPU profiles, update keys, per-stage times, validation records and subset trajectory. [Earlier pilot](task14_training.md) supplies the checkpoint. [Protocol](experimental_protocol.md) remains authoritative.

## Decision and runtime

Use seed 42 first, --prime, physical batch 1, four backwards per update (two hourly and two event), four torch CPU threads, one bounded preparation thread and zero DataLoader workers. Batch 2 is a faster candidate with two paired backwards per update. Its dropout stream and short benchmark differ from batch 1. Keep the accepted initial batch 1 for comparability. Review the first epoch's actual wall time and full-validation checkpoint before scheduling the other approved seeds.

| Measured or projected | Task 14 estimate | 14G batch 1 | 14G batch 2 |
|---|---:|---:|---:|
| Measured training graphs/s | 0.3416 | 1.157 | 1.352 |
| 772 graphs, projected min | 37.7 | 11.12 | 9.52 |
| 3,294 validation graphs, min | 91.2 projected | 10.58 measured | same validation pass |
| Projected combined min | 128.9 | 21.70 | 20.10 |
| 50 epochs per seed, projected hours | 107.4 | 18.10 | 16.76 |

Training times scale four updates to 193. Validation was measured once at batch 2 and includes independent score audit. The estimates assume full validation every epoch, persistent caches, unchanged hardware load, no early stopping, no thermal slowdown and no extra recovery time. Add about 48.5 s once per fresh process for store setup and station priming, included in the 50-epoch figures. Additional release checks, trainer initialization, checkpoint I/O and baselines are excluded. Three sequential 50-epoch runs at batch 1 project to 54.3 h. The earlier 91.2 min was a sample extrapolation. No paired full-pass speedup is claimed.

## Bottlenecks and design

At hourly 17220 the original HistoryPreparer took 2,212 ms. GraphLoader reconstructed 27 node snapshots in 2,156 ms including 20 station retrievals totaling 1,957 ms. Station and temporal feature scans, frozen encoding and repeat assembly dominated. Polars collect time was 1,527 ms. TensorAdapter.convert took 19 ms, graph construction 138 ms, ForecastIssuer 156 ms including 68 ms for timing, SupervisionAdapter 360 ms including 92 ms for the train supervision join. Alignment took 8.3 ms across 56 calls. At event 33240 following hourly 33240, 29 historical snapshots consumed 338 ms, train encoding 231 ms across 30 calls, node fields 4 ms and alignment 9.4 ms. Supervision took 104 ms originally versus 2.7 ms indexed. These are inclusive cProfile costs, not additive. Per four graphs, reference loss alignment, cohort gathering and fixed weight lookup took 238, 80 and 11 ms. CPU staging moves these operations ahead of GPU execution. The mathematical loss functions remain shared.

- The process-local store owns static graph indexes, route and interval frames, stable query slices and a separate sorted supervision index, restricted by training and validation issue IDs. Outcome tables never enter graph construction or prediction. Graph identities, edges and axes still pass through the accepted adapter. No held-out evaluation or selection. Complete file-integrity reads and scans of shared Parquet containers are distinct from selecting test observations.
- Station tensors are shared by hour across graph families. The 640-hour LRU includes 554 context and training hours with priming. A 1,536-entry LRU reuses full source node snapshots keyed by minute and family. Strict pre-issue window selection, exact current ID intersection and masks are recomputed for each graph. This avoids stale axes and duplicated expanded histories. Measured alignment cost did not justify caching pairwise maps. No learned tensors or autograd graphs are retained.
- Cache namespace is private to one loader. Its fingerprint covers release, feature contract, source implementations, eligibility logic and configs. Hour-only station keys are valid because station input is family invariant. Cutoff and family select the query slice. Sample IDs select labels. Batch-specific alignment, membership and inverse multiplicities are staged for the planned update only. The initial validation process and subsequent training benchmarks have different source fingerprints because training orchestration was still being developed during validation. No cached data crossed processes.
- Sizing basis before expansion was 3,497,464 allowed query rows, about 1.67 GiB at 512 bytes per row including supervision. A 4,735 × 101 FP32 station matrix costs 1.82 MiB per hour, around 1.14 GiB for 640 hours. A 1,389 × 96 FP32 train matrix costs 0.51 MiB, around 0.76 GiB for 1,536 entries. These estimates exclude metadata, categorical tensors and allocator overhead. Repeating station matrices for 30 positions across 23,160 training events would alone exceed 1 TiB. No expanded inventory was built.
- Actual indexed tables occupied 840.4 MiB, store initialization 1.377 s, priming 47.115 s. Peak process working set after priming was 4.54 GiB. Zero derived cache files. A 15 GiB process peak guard and 10 GiB available RAM guard provide margins within the 16 GiB cache budget and above the 8 GiB reserve. Sampled available RAM stayed above 38 GiB. Guards are sampled and cannot prevent external processes consuming memory between checks.
- One ordered future overlaps preparation and GPU work. Production removes per-stage diagnostic synchronization barriers. Finite checks and scalar logging still synchronize. Six transfer probes found median pageable transfer 9.88 ms and pinned transfer 5.89 ms, rising to 13.98 ms with pinning. Production keeps pageable histories. Static edge remapping, final history assembly and validity checks remain potential costs.

## Paired benchmarks

All throughput cases used the same 16 distinct seed-42 training keys from four updates. Separate processes ran sequentially for baseline, subset, optimized training and CPU benchmarking. Batch 2 followed observed batch 1 headroom. Both optimized cases used primed station data and a cleared node cache. The second case reused the process and CUDA initialization. Prime time is separate. Including construction and priming, the first 16 optimized batch-1 graphs took 62.33 s versus 44.50 s on the original initialized loader. Priming benefits sustained runs.

| Four updates | Original 14F B1 | Optimized B1 | Optimized B2 |
|---|---:|---:|---:|
| Wall seconds | 44.495 | 13.834 | 11.836 |
| Median / P95 preparation ms per update | 8736 / 9024 | 2193 / 2240 | 2083 / 2337 |
| Median history ms | 7249 | 1299 | 1316 |
| Extra CPU alignment and collation median ms | inside objective | 228 | 310 |
| Mean GPU utilization, samples | 14.2%, 21 | 35.5%, 6 | 53.0%, 5 |
| Peak allocated / reserved MiB | 1686 / 1888 | 1685 / 1886 | 3241 / 3398 |
| Peak process MiB | 5909 | 7896 | 8206 |

The optimized B1 rate was 3.22 times the matched baseline rate. Each optimized run hit 74 of 449 historical snapshot lookups and all 391 station calls after priming. GPU percentages come from nvidia-smi roughly every two seconds, so short-run means are approximate. Training wall times include queue fill and drain, excluding checkpoint writes.

The separate CPU sequence used min/median/max active train counts (933, 1252, 1375 hourly and 933, 1254, 1389 event) plus consecutive event minutes 24269 and 24270. Cold denotes first traversal with fresh application caches, warm the immediate second traversal. OS caches remained intact. There were eight graphs per condition.

| Preparation ms per graph | Original median / P95 | Store median / P95 |
|---|---:|---:|
| Cold sequence | 1540 / 3039 | 1393 / 2456 |
| Warm sequence | 129 / 414 | 101 / 362 |

## Full validation

The accepted four-update pilot checkpoint SHA-256 was 76fad7a3815496dad0eb60feaf8e24ebbbdf26d68c33e090137104b190733418. Chronological validation covered 54 hourly and 3,240 event snapshots exactly once in the full pass. The independent aggregation ledger reused those predictions. No best-checkpoint or patience change occurred.

- 634.821 s, 5.19 graphs/s, GPU utilization 41.6% over 303 samples, peak CUDA allocated/reserved 469.3/604 MiB, peak working set 6308 MiB. Minimum observed free system memory 40.55 GiB. Cold store setup took another 1.405 s.
- 91,769 of 95,526 historical lookups hit (96.1%). Station hits were 6,721 of 7,051 (95.3%). Overlapped producer totals were 143.26 s graph, 323.05 s history, 43.63 s issue and 17.18 s labels.
- Original aggregation and independent NumPy grouping gave the same 26.212387113776813 minute score. Each visit first averages its absolute errors within family. Score = (hourly + event)/4 + (H1 + H2 + H3)/6.

| Family | Visit MAE min | Issue MAE min | Visits | Issues |
|---|---:|---:|---:|---:|
| Hourly | 27.73985 | 34.84833 | 41,181 | 82,099 |
| Event | 27.09302 | 27.81600 | 47,109 | 128,136 |

| Actual-hour station horizon | MAE min | Eligible rows |
|---|---:|---:|
| 1 | 24.95206 | 37,321 |
| 2 | 24.96212 | 37,318 |
| 3 | 25.11083 | 37,298 |

## Scientific checks and recovery

Exact recursive input checks covered six distinct training keys and eight validation keys plus two repeated reads. Features, edges, node order, histories, offsets, presence, queries, labels, masks, training cohort tables and fixed weight lookups matched. The eight validation examples scored 34.1742473674 individually versus 34.1742473176 paired, with identical support and maximum eligible error difference 0.00001196 min. There was no second full reference pass.

Train-only mixed and hourly paired inference versus original singles yielded maximum differences of 2.39e-7 for arrival and station parameters, 1.02e-5 min for departure mean and 1.20e-7 for severe probability. The shared departure distribution and zero dwell residual were asserted. Reference versus store train gradients differed by at most 2.98e-8. Under matched dropout, CPU-staged versus standard loss gradients differed by 2.98e-8 for B1 and 1.20e-7 for B2. Objective differences were below 2e-8. Checks allow sparse FP32 reduction order with 1e-4 relative and 2e-5 absolute tolerance, 0.001 min absolute for transformed outputs. B1 and B2 update losses differed by up to 0.01055 across batch sizes with different dropout streams. Within B1 the four matched losses differed by under 2e-8.

The independent 24-update fixed subset moved from loss 10.44416 to 10.24498 and training-subset composite MAE 44.56294 to 44.11579 min. No memorization or generalization conclusion. All four heads and 2,171,943 parameters remain. FP32 and FP64 likelihoods, approved schedule and estimator are unchanged. No independent departure supervision. Historical as-of forecasting remains unverified.

229 tests passed in 31.84 s, including 215 existing tests, future perturbation, supervision isolation, cross-graph tests, CLI constraints, recovery from pending validation, rejection of partial scores and interrupted optimizer replay. Boundary recovery used a small controlled model and simulated validation to avoid repeating the full pass. CPU optimizer replay was bitwise equal in that test. Earlier real GPU replay was close but not bitwise equal. Long-run recovery on the workstation remains unmeasured.

Both full release checks passed (5 raw files, 35 physical/logical tables, 5 validation reports, architecture, manifests, metadata and pins). The frozen manifest hash remained 309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27.

## Production handoff

[CLI](../../scripts/train_dhstgn.py) examples for separately authorized use only. These examples were not executed.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.train_dhstgn --run seed42 --seed 42 --epochs 1 --prime --batch-size 1 --checkpoint-every 10
.\.venv\Scripts\python.exe -B -m scripts.train_dhstgn --run seed42 --seed 42 --resume --updates 10 --prime --batch-size 1
```

Fresh directories are exclusive under artifacts/checkpoints/production. Resume uses latest.pt and checks seed, batch size, source and configuration fingerprints, release and inventory. Epoch budgets count boundaries including a partial epoch. Updates are additional. Selection uses the entire validation grid and patience eight, with a 50-epoch cap. SIGINT requests an update-boundary save or stops validation at its next progress callback, retaining a pending validation to rerun. Forced termination recovers from the last atomic save. Progress is JSONL. See [PROGRESS.md](../../PROGRESS.md) for measured commands and changed files.
