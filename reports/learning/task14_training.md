# DH-STGN Task 14 · GPU training pilot and handoff

14 December 2026 · base 9f8ed39 · seed 42 · **PASS for full training authorization review**. No full run started. Separate approval is required. The pilot covered four updates and sampled validation. It does not demonstrate convergence, generalization, calibrated uncertainty, or baseline superiority.

## Integrity and execution contract

Both complete verifications passed for dhstgn-data-rstgcn-v1. Release SHA-256 309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27, five sources, 35 physical and logical tables (4/14/17), five reports, architecture, metadata, manifests and configuration checks were unchanged. All 215 tests passed in 24.62 seconds (204 existing and 11 new), with one PyTorch TorchScript deprecation warning. No held-out test metrics or test-based decisions.

The accepted [Task 7 protocol](experimental_protocol.md) governs estimator and selection. The department [preflight environment](pre14_cuda.md) was retained. Quadro P5000, FP32 model, original FP64 likelihoods, 2,171,943 trainable parameters, four CPU threads, no loader workers, mixed precision or compilation. The four heads remain unchanged. Reported departure shares arrival, additional dwell and independent departure loss stay zero. Independent departure evidence is unavailable. This remains a retrospective benchmark under reconstructed availability. Strict historical as-of forecasting remains unverified.

## Integrated pipeline

- [Inputs](../../src/learning/training/inputs.py) admits only frozen train and validation cutoff keys. One loader owns the static graph indexes, adapter, issue and supervision readers. The station cache grows from 4 to 128 hours within that release. A separate FIFO retains at most eight pre-issue CPU histories keyed by release, contract, minute, family, ordered node IDs, presence masks and exact branch positions. History settings and immutable source masks are fixed for the lifetime of the instance. Current graph, queries and supervision are retrieved separately. No learned activations or expanded inventory are stored.
- [Trainer](../../src/learning/training/engine.py) shuffles 386 hours and rotates a seeded permutation of 23,160 event minutes by 386 per epoch. Epochs contain 193 updates, each with two hourly and two event graphs. The Task 13 loss applies the fixed training multiplicities and global C/(mW) coefficients with m=2 per family throughout the update. Each micrograph backpropagates immediately, including empty supervision with zero contribution. There is no extra division by four. Only complete cohorts enter hierarchy. Coefficients remain zero through epoch 3 and reach 0.1 at epoch 8.
- AdamW uses betas 0.9/0.999, epsilon 1e-8, weight decay 1e-4, one global clip at 1, linear warmup to 3e-4 over 386 updates and cosine decay to 3e-5 at update 9650. Only the earliest warmup steps were exercised on real data. Schedule boundaries, hierarchy coefficients and early stopping were tested separately.
- [Validation](../../src/learning/training/metrics.py) uses analytic latent means in minutes. Absolute errors are averaged within source visit and then across visits within each family. Actual station errors are averaged per horizon. Score = (hourly visit MAE + event visit MAE)/4 + (H1 + H2 + H3)/6. The full validation path uses every validation key. Earlier checkpoints win ties. Patience is eight completed epochs.
- Trainer.run takes an explicit additional update budget and yields update and validation records. It saves latest at intervals, at the budget boundary and before validation. Trainer.resume restores an update boundary. A pending validation repeats before another step. Atomic writes use a sibling temporary file, flush, fsync and replace. The checkpoint checks seed, device, contract, release, training inventory, model/training configuration, schedule, sampler and counters. It contains model, optimizer, best score, patience, Python, NumPy and torch CPU/CUDA RNG state. Rotation and schedule are reconstructed from deterministic counters. Use fresh output directories for approved experiments. Pilot and diagnostic states are excluded from production selection.

## Paired CPU preparation

The [benchmark](../../scripts/task14_benchmark.py) selected minimum, median and maximum active train counts separately. Hourly minutes 13800, 17220, 24300 had 933, 1252, 1375 trains. Event minutes 13800, 12115, 24268 had 933, 1254, 1389. Each cutoff had three paired repetitions. All 72 reads passed exact recursive comparisons of graph tensors, history, identities, queries, labels, masks and weight lookups. Regression coverage includes future perturbations, supervision isolation, empty masks and independent graph batching.

Times in milliseconds, median / P95 across 18 measurements per condition. Cold means a fresh loader with empty application caches. Warm repeats the identical cutoff immediately. Disk and Windows file caches were not flushed. Setup is separate.

| Condition | Preparation | History | Graph |
|---|---:|---:|---:|
| Original cold | 2820.91 / 3579.16 | 2239.72 / 2833.34 | 322.92 / 471.03 |
| Optimized cold | 2801.39 / 3227.64 | 2180.83 / 2647.39 | 340.42 / 414.65 |
| Original warm | 2620.29 / 3533.31 | 2369.65 / 2902.41 | 135.04 / 194.48 |
| Optimized warm | 323.46 / 457.47 | 0.21 / 0.31 | 29.46 / 49.54 |

Original and optimized initialization medians were 722 and 749 ms. The approximately 8.1-fold warm improvement depends on exact reuse. A shuffled epoch has unique keys, so this gain cannot be applied to the epoch forecast. Cold improvements were small. Station feature and calendar scans recur on cache misses. Supervision and query retrieval remain fresh to preserve row identity. CPU alignment and device synchronization in the existing loss remain potential costs. Some CPU benchmarking overlapped the separate correctness diagnostic and regression tests. The integrated pilot followed those runs.

## Training correctness and recovery

The [diagnostic](../../scripts/task14.py) used the smallest and largest graph of each family for the fixed subset. Replaying the same train-mode dropout stream at fixed weights gave 10.444161167 accumulated versus 10.444161130 summed-reference loss. Maximum absolute gradient discrepancy was 5.96e-8 and relative L2 error 1.15e-7. Elementwise checks used atol 2e-5 and rtol 1e-4 to allow sparse reduction order differences. All checked forecasts, losses and gradient norms were finite. The final parameter displacement norm was 0.053743.

After update one, uninterrupted and restored update two yielded losses 10.434946042 and 10.434946057. Maximum parameter discrepancy was 7.45e-9. The runs were not bitwise identical. The controlled replay tested the next update on fixed data. Rotation, RNG restoration, signature rejection, ties and interrupted validation were also unit tested. Long-horizon replay remains untested.

Ten fixed-subset updates, one replay and two separate batch probes were executed. The two probes were discarded by restoring the subset state. Fixed losses by update were 10.44224, 10.43495, 10.44127, 10.43950, 10.43428, 10.42521, 10.42230, 10.41618, 10.42506, 10.39758. The training-subset selection-style MAE fell from 44.563 to 44.478 minutes. Hourly visit MAE moved from 46.215 to 46.156 and event from 71.101 to 70.993. This is modest movement during warmup. Memorization was not established.

One-graph updates peaked at 1,786 MiB reserved before paired profiling. Free memory 15,204 MiB exceeded twice this peak plus 2,048 MiB (5,620 MiB). Two heterogeneous pairs in one update took 2.801 s and peaked at 3,282 MiB allocated. An hourly pair followed by an event pair took 2.547 s and peaked at 3,131 MiB allocated. Both reserved 3,482 MiB with 11,842 MiB free after execution. These are prepared-input probes of different samples. They do not establish a throughput advantage.

## Independent integrated pilot

Fresh seed 42, one graph per forward, four backwards per update. Losses across four different draws were 10.13642, 8.39092, 10.12861 and 5.31384. Global pre-clip norms were 3.246, 2.832, 3.221 and 1.798. All post-clip norms were within 1e-6 of one. LR rose from 7.772e-7 to 3.109e-6. These different draws cannot establish a learning trend.

Synchronized wall times in ms per four-graph update including CPU overhead. Four samples make the P95 descriptive only.

| Stage | Median | P95 |
|---|---:|---:|
| Graph | 511.9 | 629.3 |
| History | 7558.0 | 8188.5 |
| Query issuance | 235.3 | 316.8 |
| Supervision | 748.8 | 755.0 |
| Transfer | 79.5 | 88.4 |
| Forward | 506.8 | 1504.3 |
| Objective | 277.2 | 304.8 |
| Backward | 1430.7 | 1451.5 |
| Clip and AdamW | 16.8 | 85.2 |
| Entire update | 11932 | 12470 |

16 graphs took 46.840 s including the pilot save, or 0.3416 graphs/s. Peak CUDA allocation was 1,686.4 MiB, reserved 1,888 MiB and cumulative process peak working set 5,539.1 MiB during training. The first forward included startup. History dominated.

### Sampled validation

Three hourly and twelve event cutoffs were evenly spaced across the approved validation indexes, endpoints included. Only 15 of 3,294 validation graphs were evaluated. This diagnostic score did not update best score or patience.

| Metric | Minutes | Eligible support |
|---|---:|---:|
| Hourly visit and issue MAE | 41.649 | 2,510 visits / 2,510 issues |
| Event visit and issue MAE | 27.611 | 409 visits / 409 issues |
| Station H1 | 27.062 | 908 rows |
| Station H2 | 27.642 | 963 rows |
| Station H3 | 24.372 | 1,139 rows |
| Sample composite | 30.494 | 15 graphs |

Visit and issue counts coincided in this sample. A repeated-visit unit test distinguishes the estimators. No full validation checkpoint was selected.

## Budget and recommendation

At measured rates, 772 training graphs take 37.7 min. Scaling 24.919 s for 15 validation graphs to 54 hourly and 3,240 event graphs gives 91.2 min. Together this projects 128.9 min per epoch, 107.4 h for 50 epochs per seed, or 13.4 continuous days for three sequential seeds. This assumes the sample rates persist, full validation each epoch and no early stopping. Validation is particularly uncertain because adjacent events may share station data and the sample overrepresents hourly graphs. Extra saves, interruptions, thermal effects and subsequent experiments are excluded.

Recommend physical batch one, four graph accumulation, two per family, original precision and zero workers. Review the first complete epoch's validation time, cache behavior, memory and checkpoint recovery before scheduling additional seeds. No mandatory correctness failure remains. Full experiments and Task 15 await approval.

[Raw aggregate measurements](task14_measurements.json) contain the paired timings, diagnostic records, pilot keys and sample support. See [PROGRESS.md](../../PROGRESS.md) for inventory and commands.
