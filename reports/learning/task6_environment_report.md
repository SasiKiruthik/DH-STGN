# DH-STGN Task 6 CPU compatibility and validation

**PASS · Ready for Task 6 review · 11 December 2026**

The adapter converted and reconciled 13 frozen graph snapshots spanning context, training, validation and testing. Synthetic and real training HGTConv diagnostics produced finite outputs and gradients. The complete suite passed 95 tests. The original 63 tests passed before implementation. [Machine-readable evidence](task6_environment_report.json) · [Tensor contract](tensor_input_contract.md)

## Validation findings

| Check | Status | Evidence |
| --- | --- | --- |
| 1. Environment | PASS | Project `.venv`, Windows 11 x64, Python 3.12.2. CPU operations passed on the Core i5-1240P laptop with Intel Iris Xe and 15.68 GiB of usable physical RAM. The diagnostics started with 2.65 GiB available and used one loader process at a time. |
| 2. Dependency versions | PASS | PyTorch 2.15.0+cpu, PyG 2.8.1 and pip 26.3. Both preflight and final `pip check` found no broken requirements. Optional PyG compiled extensions were absent. |
| 3. Synthetic HGTConv | PASS | Both node types and all six relations registered. The fixture exercised distinct relations over the same endpoints, parallel scheduled visits with different IDs, and empty nodes and relations. |
| 4. Node tensors | PASS | Contiguous `float32` matrices with exact frozen ordering and widths of 96 for trains and 101 for stations. |
| 5. Edge tensors | PASS | Six ordered `float32` attribute matrices with widths 5, 5, 12, 5, 12 and 12 in the documented relation order. All endpoints are `int64` and within their respective node bounds. |
| 6. Categories and masks | PASS | Frozen node vocabularies retain unknown index zero. Scheduled relation steps retain values 1–3. Missingness, validity, binary flags and presence use boolean tensors. |
| 7. Train supervision | PASS | Issued sample IDs, local node gathers and reported delay labels reconciled. Separate masks cover arrival, reported departure and severe delay. Independent departure provenance is false. |
| 8. Station supervision | PASS | Both actual-hour and scheduled-hour views retain station, interval, availability and cohort count. Only whole intervals in the same split are returned at horizons 1–3. |
| 9. Hierarchical supervision | PASS | Exact occurrence membership references reconcile to the train and station sidecars. Direct full-station consistency eligibility requires the complete-cohort mask. |
| 10. Temporal alignment | PASS | The four separate branches align by stable station and candidate-run IDs. Absence remains false with zero-filled tensor cells. The early event example retained offsets −16, −13, −11 and −1 minutes. |
| 11. Heterogeneous batches | PASS | Batch sizes one and two validated, including empty types, parallel visits, repeated global IDs and unequal node counts. Each bipartite endpoint and supervision reference points into its own sample. |
| 12. Devices | PASS / DEFERRED | CPU transfer and clear errors for unavailable CUDA passed. Department CUDA execution remains deferred. |
| 13. Released samples | PASS | Exact feature, category, mask, edge and identity reconciliation on nine hourly and four event-driven snapshots. Zero-train, one-train and overlapping-service samples were included. Parallel same-pair scheduled occurrences were exercised in the synthetic fixture. |
| 14. Forward/backward | PASS | Both fixtures produced finite HGTConv outputs and gradients. Masked training gathers selected 3,037 train arrival rows and 4,560 station target rows across the two views. |
| 15. Leakage isolation | PASS | Graph and history reads passed while target and membership reads were blocked. Earlier tensors and query fields matched after isolated future observation, label and membership perturbations. The adapter copies frozen values. Supervised collation rejects mixed splits. |
| 16. CPU benchmarks | PASS | Median and p95 timings and memory measurements below use four PyTorch threads, zero data-loader workers and diagnostic batches of one or two. |
| 17. Automated tests | PASS | 63 pre-existing tests before edits. The delivered suite passed all 95 tests, including 32 for Task 6. A dependency import emitted one PyTorch `torch.jit.script` deprecation warning. |
| 18. Frozen integrity | PASS | Reverified 35 physical and logical Parquet fingerprints, five raw file hashes, the architecture, all pinned metadata and five validation report hashes. The freeze digest matched preflight. |
| 19. Dependency reproduction | PASS | Exact PyTorch CPU and PyG versions are pinned separately from the existing data-layer requirements. The Windows CPU wheel and PyPI release were verified at their published sources. |
| 20. Review gate | DEFERRED / KNOWN LIMITATION | Task 7 design, baseline parity review and department GPU validation remain open. The scientific limits below apply to the retrospective benchmark. |

## Real snapshot coverage

Cutoffs are shown in the release's candidate clock. Every snapshot had 4,735 station nodes and all six relation stores. The counts describe bounded compatibility samples.

| Partition | Family | Candidate cutoff | Release minute | Train nodes | Directed edges |
| --- | --- | --- | ---: | ---: | ---: |
| Context | Hourly | 2024-09-01 00:00 | 0 | 0 | 18,672 |
| Context | Event | 2024-09-01 00:06 | 6 | 1 | 18,680 |
| Context | Hourly | 2024-09-06 21:00 | 8,460 | 1,347 | 32,158 |
| Train | Hourly | 2024-09-09 01:00 | 11,580 | 1,341 | 33,716 |
| Train | Hourly | 2024-09-09 02:00 | 11,640 | 1,339 | 32,998 |
| Train | Event | 2024-09-11 07:01 | 14,821 | 1,247 | 30,430 |
| Train | Hourly | 2024-09-16 01:00 | 21,660 | 1,306 | 33,152 |
| Train | Hourly | 2024-09-24 01:00 | 33,180 | 1,284 | 32,864 |
| Validation | Hourly | 2024-09-24 02:00 | 33,240 | 1,281 | 32,266 |
| Validation | Event | 2024-09-24 20:31 | 34,351 | 1,312 | 31,908 |
| Test | Hourly | 2024-09-26 08:00 | 36,480 | 1,256 | 30,354 |
| Test | Event | 2024-09-27 21:26 | 38,726 | 1,367 | 32,824 |
| Test | Hourly | 2024-09-30 23:00 | 43,140 | 1,273 | 32,374 |

The two-snapshot batch used training minutes 11,580 and 11,640. It contained 2,680 train nodes, 9,470 station nodes, 66,714 directed edges and 7,829 issued train queries. At minute 11,580, 106 train services had multiple active candidate runs. Recent, daily, weekly and event histories anchored at minute 21,661 aligned to a 3,767-run union. Station intervals at the final training and test hours retained only the one-hour horizon.

## CPU timing and memory

| Operation | Median ms | P95 ms | Repetitions |
| --- | ---: | ---: | ---: |
| Graph loader initialization with input hashes | 758.225 | 811.750 | 3 |
| Graph-to-tensor packing and validation | 22.990 | 26.622 | 7 |
| HeteroData construction from packed tensors | 0.256 | 0.366 | 7 |
| Query issuance including reads | 38.445 | 63.086 | 5 |
| Supervision reads, validation and tensor conversion | 600.119 | 645.818 | 5 |
| Temporal alignment from loaded snapshots | 83.281 | 83.827 | 5 |
| Two-snapshot graph and supervision batching | 69.151 | 78.224 | 5 |
| Synthetic HGTConv forward | 12.392 | 28.883 | 5 |
| Synthetic HGTConv backward | 12.896 | 15.091 | 5 |
| Real HGTConv forward at minute 11,580 | 28.847 | 47.271 | 5 |
| Real HGTConv backward at minute 11,580 | 32.422 | 44.080 | 5 |

Peak process working set was 3,084.8 MiB for the full diagnostic process, including verification, data reads and framework state. The minute-11,580 graph's numerical `x` and `edge_attr` storage was 3,448,340 bytes. The timing uses local files and may include an OS disk cache. The HGTConv check used disposable type-specific projections with diagnostic width eight and two attention heads. These choices bound the diagnostic workload. Production training memory, model quality and neural dimensions remain unmeasured.

A repeat run stopped at the real-data fixture guard with 549 MiB available. The guard requires 2 GiB before loading the fixtures. Available memory recovered to 3,346 MiB and the final run passed all 95 tests with the learning tests executed first.

## Reproduce

Run the validation with the existing Windows x64 Python 3.12.2 virtual environment from the repository root. The data-layer requirements are included by `requirements-learning.txt`. Verified direct data dependencies included NumPy 2.5.5, Polars 2.2.0, PyArrow 26.0.1, PyYAML 6.0.4 and pytest 9.2.0. The bundled CPU profile sets four PyTorch threads at validation entry. Imports do not set the thread count.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe scripts/validate_learning_environment.py
.\.venv\Scripts\python.exe -m pip check
```

For a future fresh CPU environment, use the dedicated PyTorch CPU index first, then the PyPI dependency file. These installation commands were documented from the verified wheel listings and were left unexecuted during Task 6. The installed packages do not carry an index-origin record. [PyTorch CPU wheel index](https://download.pytorch.org/whl/cpu/torch/) · [PyG 2.8.1 on PyPI](https://pypi.org/project/torch-geometric/2.8.1/) · [PyG installation documentation](https://pytorch-geometric.readthedocs.io/en/stable/install/installation.html)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-learning-cpu.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-learning.txt
```

## Frozen release and open decisions

- **PASS** · `dhstgn-data-rstgcn-v1` remains `accepted_and_frozen`. The manifest SHA-256 is `309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27`. The approved architecture SHA-256 is `3973b5f873d89ad248f21de4dd9abea0585598dcbad35b7d71c0211629cb5112`. The four prediction heads and Passenger and Admin deliverables remain part of the approved scope. [Freeze manifest](../../configs/data_layer_release.json)
- **KNOWN LIMITATION** · Candidate timing uses assumed source dates, clocks and availability proxies. Strict historical forecasting eligibility is zero. Reported labels remain the basis for retrospective evaluation, and independent departure provenance and identifiable physical dwell residuals remain unavailable.
- **KNOWN LIMITATION** · The timetable, run activity and interaction relationships are conditional proxies. Repeated queries are correlated. Direct full-station consistency requires complete cohort alignment.
- **DEFERRED** · The frozen Task 5 report preserves its three original deferred entries. Task 6 supplies CPU compatibility evidence for the first. Exact baseline protocol parity, model and embedding dimensions, temporal lengths, uncertainty and probability-aware consistency remain open. CUDA execution requires an approved department environment. [Frozen handoff](../data_audit/learning_phase_handoff.md)

The learning modules follow the suggested `src/learning/data/` layout. The diagnostic network lives in the validation script. Task 6 is ready for review at local starting commit `e8380fc7dcc9afcbf0e5f5fa0825f5ef8975983d`, with uncommitted implementation and report files.
