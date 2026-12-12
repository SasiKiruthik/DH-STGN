# DH-STGN Task 11 production adaptive bidirectional hierarchical fusion

Task 11 is complete and awaiting review as of 12 December 2026. The hierarchy consumes ordered train and station representations from Task 10 and applies the two cross-level updates in Section 4 of the accepted Task 7 design using the frozen September 2024 RSTGCN release. Task 12 requires separate authorization. [Mathematical design](mathematical_design.md) · [Tensor input contract](tensor_input_contract.md)

## Production equations and interface

Bottom-up combines `latest_observed_at` and `scheduled_to_visit` into station destinations. Top-down combines `observed_train` and `scheduled_train` into train destinations. Both directions read the original Task 10 rows \(F_T\) and \(F_S\).

\[
\ell_e=w_d^\top\tanh(A_dF_j+B_dF_i+C_rg_e)+b_r,\qquad
M_i=\sum_{e\to i}\alpha_e V_rF_j,\qquad
\alpha_e=\mathrm{softmax}_{e'\to i}(\ell_e).
\]

Each destination has one stable sparse normalization over eligible edge instances from both relations in its direction. The forward pass keeps repeated edge pairs separate, including parallel scheduled occurrences. Source and destination projections are shared within a direction, while edge, value and score-bias parameters are relation-specific. Sparse accumulation sums the weighted messages by destination.

\[
\gamma_i=\sigma(W_G[F_i;M_i]+b_G),\qquad
\widetilde F_i=\mathrm{LN}(F_i+\gamma_i\odot M_i).
\]

Only destinations with incoming eligible edges enter the gate and LayerNorm, including covered destinations whose messages sum to zero. Uncovered present rows retain their exact original values. A false presence mask on either endpoint excludes an edge and absent output rows are zero. The gate uses the affine module's default initialization and the accepted LayerNorm epsilon. Scalar relation-score biases start at zero, following the existing relation-bias convention.

| Tensor | Shape |
| --- | --- |
| Original and enriched node rows | `[N_v, 128]` |
| Directional source and destination projections | `[N_src, 64]`, `[N_dst, 64]` |
| Encoded relation rows and projected edge terms | `[E_r, 32]`, `[E_r, 64]` |
| Logits and weights | `[E_r]` conceptually, with one score column during normalization |
| Relation value rows and destination aggregates | `[U_r, 128]` and `[N_dst, 128]` |
| Gate input and output over covered destinations | `[N_covered, 256]`, `[N_covered, 128]` |

`U_r` counts the unique eligible source rows for relation `r`. Each scheduled occurrence still contributes its own score, normalized weight and message instance.

`HierarchicalFusion` accepts Task 10 node rows, a current `GraphInput` or `GraphBatch`, and encoded edges on that graph. Rows bind to the supplied current graph unless the caller supplies separate node or edge source graphs. The boundary validates node and relation shapes, dtype, device, endpoint bounds and graph batch isolation. When supplied, distinct source graphs must match snapshot or batch identity, node order and masks, and the edge source must match row order, frozen numerical attributes and scheduled occurrence IDs. Diagnostics provide detached coverage, incoming counts, edge weights, relation allocation and summarized gate statistics.

`HierarchicalEncoder` integrates the previous stages and reuses one current-input projection and one execution of the existing edge encoder. Additive optional arguments to the two upstream encoder methods pass the same differentiable edge embeddings into SHGT and the hierarchy. The hierarchy reads current graph tensors and uses only the four specified cross-level relations. Keyword switches `bottom_up` and `top_down` support A6, A7 and A8, with both directions enabled by default. [Ablation protocol](experimental_protocol.md)

## Parameter and mathematical reconciliation

| Component | Per direction | Across both |
| --- | ---: | ---: |
| Shared source projection | 8,192 | 16,384 |
| Shared destination projection | 8,192 | 16,384 |
| Relation edge projections | 4,096 | 8,192 |
| Relation value projections | 32,768 | 65,536 |
| Relation score biases | 2 | 4 |
| Direction score vector | 64 | 128 |
| Adaptive destination gate | 32,896 | 65,792 |
| Affine LayerNorm | 256 | 512 |
| **Total** | **86,466** | **172,932** |

Tasks 8–11 total **2,084,976 unique trainable parameters**, including one shared input projection and one shared edge encoder. The measured inventory matches Task 7.

The independent reference enumerates individual incoming edge instances per destination, computes a local softmax and expands the normalization into its mean, population variance and affine transform. The production outputs and edge-aligned weights matched for both directions at FP32 absolute tolerance `3e-6` and relative tolerance `3e-5`. The focused tests also checked extreme finite logits, uncovered fallback, gates on covered zero-message destinations, zeroed presence masks, simultaneous updates, permutations, batch isolation, upstream and direct edge gradients, directional switches, supervision isolation, evaluation determinism and a temporary state-dictionary round trip.

The full suite passed **157 tests in 37.13 seconds**, including 17 Task 11 tests and all 140 earlier tests. PyTorch emitted one existing TorchScript deprecation warning.

## CPU methodology

The profiler uses the existing FP32 CPU environment with four PyTorch threads and zero data-loader workers. Each invocation checks the 2 GiB available-memory guard before loading its frozen graph or batch. Graph and history preparation and validation occur outside the model timings. Integrated inference and backward run in separate processes. Backward uses evaluation-mode modules, random initialization and a synthetic objective on eight output features. Fusion-only timings reuse the upstream node rows and encoded edges. Process working set is measured over the invocation lifetime.

The MAC inventory includes direction-specific node projections, edge projections and scores per eligible occurrence, value projections for unique active source rows within each relation, weighted value accumulation and adaptive gates on covered destinations. Bias additions, non-linearities, softmax, normalization and graph indexing are outside this MAC inventory. Task 7's approximately 0.52 billion reference MACs included full destination gates and relation value projections over the full source axes. [Task 7 feasibility estimate](complexity_and_feasibility.md)

## Frozen integration and coverage

Full integrated forward and backward diagnostics passed at four frozen cutoffs. The input adapter reconciled all node IDs, relation tensors and scheduled visit IDs against the raw snapshots. Hierarchy outputs matched integrated outputs in source row order, and every uncovered present row exactly matched its Task 10 input.

| Minute | Train / station rows | Directed graph edges | Eligible edges, bottom-up observed / scheduled, then top-down observed / scheduled | Stations covered / total | Trains covered / total | Max covered attention sum error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 / 4,735 | 18,672 | 0 / 0 / 0 / 0 | 0 / 4,735 | 0 / 0 | 0.00e+0 |
| 26 | 6 / 4,735 | 18,728 | 6 / 18 / 6 / 18 | 17 / 4,735 | 6 / 6 | 1.19e-7 |
| 11,580 | 1,341 / 4,735 | 33,716 | 1,341 / 3,938 / 1,341 / 3,938 | 1,307 / 4,735 | 1,341 / 1,341 | 2.38e-7 |
| 11,880 | 1,269 / 4,735 | 30,746 | 1,269 / 3,444 / 1,269 / 3,444 | 1,624 / 4,735 | 1,269 / 1,269 | 2.38e-7 |

At minute 11,580, mean observed / scheduled attention allocation across covered destinations was 25.25% / 74.75% bottom-up and 25.35% / 74.65% top-down. At minute 11,880, scheduled visits **18,554** and **18,556** shared the same endpoint pair and retained separate rows in both directions. No cross-level edges exist at minute zero, so all station rows use exact identity fallback.

Both training cutoffs produced finite, nonzero gradients in every shared input, shared edge encoder, SHGT, GD-TCN, spatial-temporal fusion and hierarchical parameter tensor. On the reference graph, each direction exercised all 13 of its parameter tensors. The isolated hierarchy diagnostics also traced gradients back to the encoded edge rows. No hierarchy parameters were exercised at minute zero, as expected.

## CPU measurements

Latency is reported in milliseconds as median / p95 over three warm repetitions per stage. The last column uses the larger peak working set of the per-cutoff forward and backward processes.

| Minute | Hierarchy inference | Hierarchy autograd forward | Hierarchy backward | Integrated inference | Integrated autograd forward | Integrated backward | Peak working set (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.525 / 1.711 | 3.511 / 4.604 | 2.396 / 2.489 | 182.613 / 193.527 | 153.915 / 173.960 | 299.597 / 304.424 | 970.0 |
| 26 | 7.750 / 10.793 | 11.869 / 13.347 | 14.812 / 15.414 | 555.651 / 585.870 | 636.232 / 689.782 | 1256.331 / 1280.820 | 1,944.3 |
| 11,580 | 29.290 / 31.482 | 36.061 / 36.913 | 63.847 / 67.874 | 2556.793 / 2584.150 | 2572.181 / 2727.202 | 5884.953 / 5996.829 | 2,864.5 |
| 11,880 | 29.378 / 30.692 | 34.020 / 40.232 | 59.931 / 61.278 | 2465.468 / 2567.622 | 2663.751 / 2673.643 | 5579.615 / 6489.345 | 2,996.8 |

The independent batch at minutes 0 and 26 matched separate execution and returned train `[6,128]` and station `[9470,128]` rows. Integrated batch inference was **786.435 / 794.949 ms** median / p95 and peaked at **1,757.4 MiB**. All full-size and batch checks completed under the memory guard. The maximum process working set was **2,996.8 MiB** during integrated backward at minute 11,880.

At minute 11,580, the implemented hierarchy accounts for **284,008,064 estimated MACs**. Of these, 99.55 million are for directional node projections, 22.30 million for edge projections and scoring, 74.04 million for relation value projections, 1.35 million for weighted accumulation and 86.77 million for adaptive gates. Unique-source reuse within each relation and gating only covered destinations account for the difference from the Task 7 planning estimate.

## Integrity and repository scope

Preflight and final checks matched all 35 production table physical and logical fingerprints, five raw input hashes, the architecture and pinned configurations, metadata and validation reports. `dhstgn-data-rstgcn-v1` remains accepted and frozen. `pip check` and `git diff --check` passed.

The starting Git commit was `33f30eff23387c5835bddf7e4dd5d93f548785f4` on `main`. Git advanced independently to `f2c75e3ecb5c9037d23b57d10dd63216bca8b5f8`, which records the accepted Task 10 work. Of the 86 protected starting hashes, only the additive integration changes to `spatial_encoder.py` and `spatial_temporal_fusion.py` changed hashes. Accepted Task 7 specifications, configurations and previous validation evidence matched. The index is empty and the Task 11 changes remain local. [Machine-readable Git status, hashes and validation evidence](task11_hierarchical_fusion_report.json)

Task 11 added the production hierarchy module, focused tests, bounded profiling script and two reports. It also updated the three project status documents. The runs used the existing environment, frozen release and synthetic backward objectives. [Progress log](../../PROGRESS.md)

## Limitations

The bounded CPU evidence covers the implemented encoders and fusion stages. Full-model runtime, training memory, department CUDA, baseline protocol parity and supervision throughput remain open. The frozen data still has station-only weekly evidence, unverified strict historical forecasting validity and unavailable independent departure provenance and physical dwell supervision. Repeated forecast correlation and conditional graph relationships remain scientific limitations.
