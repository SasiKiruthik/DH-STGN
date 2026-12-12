# DH-STGN Task 7 feasibility and review report

**Task 7 design complete and awaiting review · 11 December 2026.** The specification retains the approved Learning & Prediction blocks, four heads and downstream deliverables. The frozen release remains the sole dataset. The initial model has **2,171,943 trainable parameters** in RSTGCN reported-delay mode and **2,180,459** with a future trainable adaptive dwell estimator. These counts follow the specified matrices. The end-to-end network is a design for later implementation and profiling. [Mathematical design](mathematical_design.md) · [Exact shapes](model_tensor_shapes.md) · [Machine-readable evidence](mathematical_design.json)

## Component parameters

Let \(D=128,\ G=32,\ K=4,\ A=64,\ F=256,\ R=6,\ k=3\). A biased affine \(a\to b\) has \(L(a,b)=(a+1)b\) parameters. Affine LayerNorm contributes \(2D\). This count includes unknown embedding rows. The current departure mode uses no additional parameter tensors.

| Component | Count formula | Parameters |
| --- | --- | ---: |
| Six categorical tables and two node-type rows | Sum of rows × width | 300,408 |
| Elapsed embedding | \(L(3,8)\) | 32 |
| Node projections and norms | \(L(152,D)+L(173,D)+4D\) | 42,368 |
| Edge encoders | \(\sum_r L(d_{e,r},G)\) | 1,824 |
| SHGT, two layers | \(2\{2[D^2+L(D,D)+L(D,F)+L(F,D)+4D]+R[2D^2+KG+K+DG]\}\) | 841,264 |
| Six regular gated temporal layers | \(6[2(kD^2+D)+2D]\) | 592,896 |
| Irregular recurrence | \(2L(2D+1,D)+D+2D\) | 66,432 |
| Four temporal branch scores | \(4(D+1)\) | 516 |
| Spatial-temporal fusion | \(2[L(2D,D)+2D]\) | 66,304 |
| Simultaneous bidirectional hierarchy | \(2[2DA+2(GA+1+D^2)+A+L(2D,D)+2D]\) | 172,932 |
| Two query horizon tables | \(2(3\times8)\) | 48 |
| Train query MLP | \(L(276,D)+L(D,D)\) | 51,968 |
| Station query MLP | \(L(136,D)+L(D,D)\) | 34,048 |
| Arrival head | \(L(D,3)\) | 387 |
| Station head | \(L(D,3)\) | 387 |
| Severe head | \(L(D,1)\) | 129 |
| Reported departure arithmetic | Parameter-free map | 0 |
| **RSTGCN total** | Sum above | **2,171,943** |
| Future adaptive dwell increment | \(L(D,64)+L(64,4)\) | 8,516 |
| **Future adaptive total** | RSTGCN design plus adaptive dwell | **2,180,459** |

SHGT counts Q/O and the two norms and feedforward maps per type. K/V, edge scores, edge messages and score biases are relation-specific per layer. The hierarchy counts directional query/neighbor maps, two relation-specific edge and value maps per direction, and two gated destination updates. No parameters are counted for release-derived normalizers or the configured \(\rho\).

## Temporal evidence and hierarchy support

The read-only scan applied the proposed strict pre-issue windows to all 720 hourly anchors and the frozen activity intervals. Each percentage is the share of current candidate-run/cutoff pairs with at least one present same-run history row in a branch, so these counts reflect identity rather than merely a nonempty time grid.

| Split | Hourly cutoffs | Current run/cutoff pairs | Recent | Daily | Weekly | Event |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Context | 168 | 182,470 | 92.96% | 12.75% | 0% | 99.94% |
| Train | 386 | 468,573 | 93.50% | 14.66% | 0% | 99.95% |
| Validation | 54 | 64,409 | 93.75% | 14.63% | 0% | 99.96% |
| Test | 112 | 134,620 | 93.34% | 14.26% | 0% | 99.95% |

Station axes are available at every retained grid position. Hourly context has recent, daily, weekly and prior-event support at 167, 144, 0 and 167 cutoffs respectively. All 386 supervised training hours have each branch on the station axis. Weekly training has 654 total time positions, a mean of 1.69 per training hour and only 50 hours with all three positions. Validation and test hourly issues have three preceding weeks. The seventh daily position and the first weekly position are the same timestamp. Their separate pathways cannot be treated as independent evidence.

Across 43,089 event anchors, recent, daily, weekly and event clock support counts in context are 9,969, 8,640, 0 and 9,968. Each branch is available by clock on all 23,160 training, 3,240 validation and 6,720 test event anchors. Run identity coverage was checked on four event cutoffs and nine hourly reference cutoffs against the Task 6 current node counts. Across all frozen run-state intervals, the longest earliest-to-latest activity span is 4,901 minutes. One weekly step is 10,080 minutes and the event-to-hour alignment only adds lag. This rules out weekly history for a current candidate run throughout the release, including event issues. Skip the all-masked weekly train slice and preserve learning from available weekly station history. The early anchor at minute 22 uses event cutoffs 6, 9, 11 and 21 with offsets \(-16,-13,-11,-1\).

The primary actual-hour cohort denominators count available station targets, with one row per cutoff and horizon. Complete coverage selects a narrower population with more support at the first horizon and substantial singleton prevalence. The JSON has complete, partial and singleton counts for both views.

| Split | Horizon | Complete / available | Complete singleton / complete |
| --- | ---: | ---: | ---: |
| Train | 1 | 288,701 / 377,817 | 209,850 / 288,701 |
| Train | 2 | 139,803 / 377,789 | 103,809 / 139,803 |
| Train | 3 | 50,631 / 377,747 | 40,522 / 50,631 |
| Validation | 1 | 28,227 / 37,321 | 22,529 / 28,227 |
| Validation | 2 | 12,911 / 37,318 | 10,446 / 12,911 |
| Validation | 3 | 4,560 / 37,298 | 3,882 / 4,560 |
| Test | 1 | 75,595 / 98,669 | 56,255 / 75,595 |
| Test | 2 | 36,451 / 98,574 | 27,734 / 36,451 |
| Test | 3 | 12,925 / 98,390 | 10,533 / 12,925 |

For example, training complete coverage falls from about 76% to 13% over the three horizons. An apparent average hierarchy gain may therefore reflect the hours and group sizes with observable complete coverage. Comparisons must use identical support and report the complete-cohort diagnostics separately. The shared-correlation model and the use of visit marginals for selected membership remain approximations. Full coverage of the released eligible members supplies an exact join, while the probabilistic objective remains a regularizer.

## Work per graph

Use \(N=N_T+N_S\), \(E=\sum_r E_r\), \(E_x\) for cross-type instances, \(P_v^b\) for actually present node-time positions by type, and \(N_b\) for the node axis processed by the regular branch. Let \(J\) be station groups and \(M\) matched train rows. All formulas are for forward work. Matrix terms are multiply-accumulate counts (MACs), with elementwise operations and sparse memory traffic recorded separately.

| Operation | Leading compute and storage |
| --- | --- |
| Node categories and input | Embedding lookup \(O(\sum_i d_{{\rm emb},i})\). Current and history projection \(\sum_{v} (N_v+\sum_b P_v^b)I_vD\) when packed by presence. Raw x/masks and projected tensors dominate storage. |
| Edge encoding | \(\sum_r E_r d_{e,r}G\) plus activation. Store \(O(EG)\). |
| SHGT per layer | \(N(2D^2+2DF)+2D^2\sum_rN_{{\rm src},r}+E[G(K+D)+2D]\) plus \(O(EK+ND)\) normalization. Edge gather and message buffers \(O(ED)\) plus \(O(EK)\) logits and weights, \(O(ND+NF)\) nodes and FFN. Each dtype/device changes the byte cost; the sparse formula alone implies no measured speedup. |
| Regular GD-TCN | \(2kD^2\sum_b N_b L_b\,\mathrm{layers}_b\). Saved activations scale with \(\sum_b N_b L_b\,\mathrm{layers}_b D\). Left padding adds small dilation-dependent storage. |
| Irregular event | \(2(2D+1)D\sum_v P_v^{\rm event}\) plus \(O(PD)\) decay, state and normalization; dense masking can process absent slots at the same upper shape. Training retains time-state activations. |
| Branch scores and spatial-temporal fusion | At most \(4ND\) score operations, plus \(2ND^2\) for feature gates and \(O(ND)\) elementwise math. |
| Bidirectional hierarchy | \(2NDA+4ND^2+E_x(GA+A+D)\) with shared directional node projections and per-relation value projections reused over edges. Use \(O(E_xA+E_xD+ND)\) gather and output buffers. |
| Query MLPs | \(Q_T(276D+D^2)+Q_S(136D+D^2)\) plus indexed joins. A deterministic occurrence row lookup costs linear expected work after indexing, or sort-and-join bounded by \(O((E_x+Q_T)\log(E_x+Q_T))\). |
| Heads | \(D(4Q_T+3Q_S)\) for arrivals, station and severe affine maps. Bounded transforms, per-row scores and deterministic departure arithmetic are \(O(Q_T+Q_S)\). |
| Adaptive dwell and departure | Future MLP 8,448 MAC per query, then \(O(Q_T)\) point arithmetic or \(O(BQ_T)\) for \(B\) conditional quadrature or paired-sampling draws. |
| Hierarchical objective | Group reductions \(O(M+J)\) time using incidence indices and diagonal-plus-rank-one covariance. \(O(J)\) accumulator storage in addition to the released \(O(M+J)\) references. |

At training minute 11,580 the frozen sample has 1,341 train runs, 4,735 stations, 33,716 directed edges, 3,938 train queries and up to 14,205 station queries for the primary three horizons. Edge counts in the documented order are 18,672 / 1,341 / 3,938 / 1,341 / 3,938 / 4,486. The history cap yields 28 positions and a 9,247-run union. Other inspected anchors had unions up to 12,830 among the examples in the JSON, so the temporal axis matters even at batch one. Projecting only valid current-axis history positions costs about 3.34B MAC in this sample, plus about 0.13B for the current rows. Edge encoding costs about 0.008B, both SHGT layers 2.69B, dense regular convolutions 30.46B, and event recurrence 3.20B on present positions. Spatial-temporal fusion costs about 0.20B, bidirectional hierarchy 0.52B, query MLPs 0.68B and linear heads 0.007B. These are engineering estimates excluding backward and implementation workspaces. The dense reference includes all-masked work. Bound historical gathers by branch window and current candidate-run IDs, and skip entirely unavailable branches for each sample and node type while preserving the masked output. The regular convolution estimate describes the initial 12-position recent window. Profile the 15-position sensitivity separately.

## Memory and practical feasibility

| FP32 quantity at reference cutoff | MiB |
| --- | ---: |
| Current numeric node/edge features | 3.29 |
| Raw numeric history on the full run union | 145.90 |
| Raw numeric history restricted to the current axes | 64.83 |
| Projected current-axis history | 83.07 |
| One SHGT edge-value buffer / score buffer | 16.46 / 0.51 |
| One regular layer activation per node/channel/time, accumulated over all regular layers | 151.31 |
| Parameters / gradients / two AdamW moments | 8.29 / 8.29 / 16.57 |

These rows exclude CPU identity strings, categorical/mask storage, index arrays and general loader working memory. Raw current snapshots and historical numeric tensors are separate from activations retained by autograd. As a planning subtotal, 4–8 regular temporal saved arrays, 2–4 edge-value arrays per layer and 4–6 event state equivalents, plus compact raw history, projected history, optimizer state, graph and query buffers, suggest roughly 1.0–1.7 GiB of model-side tensors for one reference graph. For two similarly sized graphs processed concurrently the estimate is approximately 2.0–3.4 GiB with parameter and optimizer tensors shared. Sequential gradient accumulation releases each graph's activations after backward and keeps the gradient buffers for the update. Sparse scatter internals, FFN and fusion intermediate lifetimes, PyTorch workspaces, allocator fragmentation, device copies and loader retention can materially change the peak.

Task 6 measured peak working set of 3,084.8 MiB for its diagnostic process including release reads. That process did not include the full model. The estimates above are planning inputs. Full-model peak memory, runtime and throughput on CPU or GPU still require measurement. Department CUDA, hardware, available VRAM, precision and actual batch feasibility remain unverified.

Supervision reads, validation and tensor conversion were 600.119 ms median and 645.818 ms p95 in the Task 6 CPU benchmark. Retrieval latency is a potential training bottleneck. Future profiling can assess a bounded cache of approved realized sidecars, indexed retrieval or prefetching without mixing splits or leaking labels. Those changes are outside this design.

## Training feasibility and future GPU profiling

| Planned training work | Count |
| --- | ---: |
| Graph executions per epoch (386 hourly + 386 event) | 772 |
| Optimizer updates per complete epoch (772 ÷ 4) | 193 |
| Graph executions over 50 complete epochs per seed | 38,600 |
| Graph executions across three complete 50-epoch seeds | 115,800 |

These are training counts before early stopping and exclude validation, profiling and ablations. They do not measure runtime. Profile supervision retrieval and model compute separately across representative hourly and event graphs before extrapolating an end-to-end budget.

After separate implementation and GPU authorization, run these stages in order:

1. Run a single-graph forward pass. Record graph shape, synchronized device time, host memory and peak allocated and reserved GPU memory.
2. Add a single-graph backward pass. Verify finite gradients, including the production likelihood kernels at permitted parameter extremes, and record the backward time and peak.
3. Measure one optimizer step with gradient clipping and AdamW state allocation.
4. Profile one four-graph accumulation update with per-graph backward, released activations and fixed update-level normalizers.
5. Run a representative short training sequence across graph sizes and issue families. Record per-stage latency, throughput, memory headroom and observable variation.
6. Profile a pilot epoch with validation. Measure both elapsed times and check the held-out metrics, including consistency diagnostics.
7. Select the full training budget, batch size and precision from measured runtime, memory headroom and validation behavior.

The GPU procedure is prospective. [Accumulation and training protocol](experimental_protocol.md#objective-weighting-family-balance-and-selection)

## Validation and review gate

The standalone CPU checks verify ordered input and category contracts, stable sparse segment math with empty and parallel edges, causal and masked history, elapsed-time sensitivity, finite probability/loss gradients and moments, monotone quantiles, severe threshold semantics, covariance PSD, complete-cohort gating, empty supervision, signed departure cases and paired uncertainty. Numerical checks are small fixtures, while coverage counts and input widths are measured from the frozen release. The main report specifies all transformations and the dwell report records the synthetic timing examples. [Executable evidence](mathematical_design.json) · [Dwell checks](unified_dwell_specification.md)

Preflight and final verification matched all 35 physical and logical table fingerprints, five raw files, the architecture SHA-256 and all pinned configs, metadata, manifests and validation reports. Python 3.12.2, PyTorch 2.15.0+cpu and PyG 2.8.1 were confirmed. `pip check` found no broken requirements. Both automated runs passed all 95 existing tests. The final suite took 16.27 seconds and emitted one PyTorch `torch.jit.script` deprecation warning. Task 7 added a standalone validator and design artifacts, with no production components, datasets, dependency changes, training runs, commits or pushes. [Progress log](../../PROGRESS.md)

The design leaves independent dwell supervision unavailable, strict historical validity unestablished, station-only weekly evidence limited, distribution suitability and correlation unvalidated, and realized-cohort selection unresolved. Original baseline parity and department CUDA are pending. Full-model runtime and training memory, novelty and predictive superiority await later evidence. The specification is ready for review as the input and SHGT implementation contract for Task 8. Confirm projection and mask shapes, exact scheduled occurrence handling, segment normalization across relation instances and empty-neighbour output in the first authorized implementation. Profile bounded real CPU snapshots before expanding the scope. Task 8 awaits separate authorization. [Model configuration](../../configs/model_design.yaml) · [Training configuration](../../configs/training_initial.yaml)
