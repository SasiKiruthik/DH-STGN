# DH-STGN Task 9 production temporal encoder

Task 9 is complete and awaiting review as of 12 December 2026. The temporal encoder uses the accepted Task 7 mathematical design and the frozen RSTGCN September 2024 release. It produces separate train and station temporal embeddings for Task 10, which awaits separate authorization. [Accepted mathematical design](mathematical_design.md) · [Tensor input contract](tensor_input_contract.md)

## Cutoffs, identity and interfaces

| Branch | Maximum positions | Position selection | Temporal operation |
| --- | ---: | --- | --- |
| Recent | 12 | Hourly cutoffs before the issue | Kernel 3, dilations 1, 2, 4, receptive field 15 |
| Daily | 7 | 24-hour intervals before the issue's floor hour | Kernel 3, dilations 1, 2, receptive field 7 |
| Weekly | 3 | 168-hour intervals before the issue's floor hour | Kernel 3, dilation 1, receptive field 3 |
| Event | 8 | Indexed event cutoffs strictly before the issue | Gated elapsed-time recurrence |

Recent history ends at the previous hour for a whole-hour issue and at the floor hour for a nonhourly issue. The preparer selects strictly earlier clock positions directly, retaining chronological signed minute offsets and internal missing positions. The 15-position recent window remains a sensitivity experiment.

`HistoryPreparer.prepare(current)` reads each historical node snapshot through `GraphLoader.get_node_snapshot`. It applies the same cutoff-local state and frozen feature encoders used by the full graph loader. It selects current candidate-run IDs before constructing historical train features, matches stations by global index, and gathers each categorical sidecar using the same row indices as its numeric features and mask. The snapshot cache is local to one preparation and reuses repeated keys such as daily position seven and weekly position one. The preparer reads node inputs only.

| Tensor | Shape | Data type |
| --- | --- | --- |
| Aligned historical numeric inputs | `[L_b,N_T,96]`, `[L_b,N_S,101]` | FP32 |
| Historical category indices, per field | `[L_b,N_v]` | int64 |
| Historical presence and offsets | `[L_b,N_v]`, `[L_b]` | bool, int64 |
| Projected history | `[L_b,N_v,128]` on the aligned axis | FP32 |
| Branch readouts, masks and scores or weights | `[N_v,4,128]`, `[N_v,4]`, `[N_v,4]` | FP32, bool, FP32 |
| Final temporal embeddings | `[N_T,128]`, `[N_S,128]` | FP32 |

`TemporalEncoder(current, history, spatial.input_representation)` preserves current-node row order. For a Task 6 `GraphBatch`, pass a tuple of prepared histories in batch order. Graph offsets keep each sample's states independent, including when IDs repeat. `PreparedHistory.to(device)` moves tensors and carries CPU identity metadata through unchanged. Optional diagnostics expose branch masks and weights.

## Equations and parameter reconciliation

Current and historical inputs share the Task 8 affine → GELU → LayerNorm → presence mask projection, including the categorical embeddings, type embeddings and elapsed affine. The input projection has no dropout. The temporal encoder receives that module as an argument, so the spatial encoder owns the single parameter registration. Historical rows use their actual signed offsets through `project_history`.

For each regular layer, the causal filter and gate independently compute \(c_L(h)_j=b+\sum_{a=0}^2W_a h_{j-aL}\). Conv1d stores the tap for \(a=0\) last in its kernel. Zero left padding of \(2L\) preserves the grid and blocks information from later positions. The layer applies \(m_j\,\mathrm{LN}(h_j+\mathrm{Drop}_{0.1}(\tanh(c_{\mathrm{filter}})\odot\sigma(c_{\mathrm{gate}})))\). Each branch reads the last present row. Computation skips entirely unavailable branches and compacts wholly absent node sequences. It retains all grid positions for each sequence it processes.

For event positions, \(\delta\) is zero at each node's first present event and the actual elapsed minutes since its previous present event thereafter. With \(r=\mathrm{softplus}(\theta)\), \(s^-=s\odot\exp(-r\delta/60)\), and \(a=[h^0;s^-;\log(1+\delta/60)]\), the recurrence uses \(c=\tanh(W_ca+b_c)\), \(z=\sigma(W_za+b_z)\) and \(s'=\mathrm{LN}(z\odot c+(1-z)\odot s^-)\). Absent positions emit zeros and leave state and the last-present clock unchanged. The final state decays from its last present event to the issue minute.

For each available branch, \(w_b^\top u_b+b_b\) supplies the score. Masked softmax weights sum to one over available branches, and unavailable branches receive zero. A node with no history receives its exact current projection. The current presence mask zeros absent current rows.

| Component | Trainable parameters |
| --- | ---: |
| Recent GD-TCN, 3 layers | 296,448 |
| Daily GD-TCN, 2 layers | 197,632 |
| Weekly GD-TCN, 1 layer | 98,816 |
| Regular GD-TCN subtotal | 592,896 |
| Irregular event recurrence | 66,432 |
| Four branch scores | 516 |
| New temporal parameters | **659,844** |
| Tasks 8 and 9, unique | **1,845,740** |

Branches have distinct regular weights, with shared weights across train and station types within each branch. All counts reconcile with the accepted Task 7 estimates. The combined count includes 1,185,896 accepted Task 8 parameters and counts the shared projection once.

## Validation

The standalone tests compare the temporal code with independent per-position convolution and per-node event recurrences. The event fixture uses issue minute 22 and offsets `[-16, -13, -11, -1]`. The FP32 comparisons use absolute tolerance `3e-6` and relative tolerance `3e-5` for differences in operation order. Dropout-free and controlled-dropout comparisons check masking and row compaction. Tests also cover optimized and dense gradient agreement, extreme finite logits, historical category and identity alignment, permutation equivariance, independent batching, shared gradients, deterministic evaluation, temporary state reload and unchanged SHGT behavior.

The full suite passed 129 tests in 33.63 seconds, including 16 Task 9 tests and all 18 Task 8 tests. It emitted one PyTorch deprecation warning. `pip check` passed.

## Frozen graph checks

| Issue minute | Case | Current runs / stations | Positions, recent / daily / weekly / event | Historical train union | Same-service overlaps |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Hourly context | 0 / 4,735 | 0 / 0 / 0 / 0 | 0 | 0 |
| 26 | Irregular event | 6 / 4,735 | 1 / 0 / 0 / 4 | 5 | 0 |
| 11,580 | Hourly training | 1,341 / 4,735 | 12 / 7 / 1 / 8 | 9,247 | 106 |

Available-node counts report the number of current nodes with a branch readout. Present-position counts sum the true masks on the current axis.

| Issue minute | Node type | Available nodes, recent / daily / weekly / event | Present positions, recent / daily / weekly / event |
| ---: | --- | ---: | ---: |
| 0 | Train | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 0 | Station | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 26 | Train | 0 / 0 / 0 / 5 | 0 / 0 / 0 / 13 |
| 26 | Station | 4,735 / 0 / 0 / 4,735 | 4,735 / 0 / 0 / 18,940 |
| 11,580 | Train | 1,296 / 208 / 0 / 1,341 | 10,025 / 222 / 0 / 10,715 |
| 11,580 | Station | 4,735 / 4,735 / 4,735 / 4,735 | 56,820 / 33,145 / 4,735 / 37,880 |

The frozen event issue at minute 26 used offsets `[-20, -17, -15, -5]`. Exact offsets, bounded and unbounded history equivalence, numeric and category ordering against the original full snapshot API, presence masks, finite embeddings and exact no-history fallback passed. At minute 11,580, the weekly train branch was skipped, and the weekly station branch produced a readout for all 4,735 stations. [Machine-readable evidence](task9_temporal_encoder_report.json)

Backward checks found finite gradients on all exercised paths. At minute 0 only the shared current projection was exercised. At minute 26, 29 of 51 temporal parameter tensors received gradients. At minute 11,580, all 51 temporal parameter tensors and all 17 shared input parameter tensors received finite gradients. The independent real batch combined minutes 0 and 26, producing `[6,128]` train and `[9470,128]` station tensors that matched the separate runs.

## CPU profiling and complexity

The diagnostic uses Python 3.12.2, PyTorch 2.15.0+cpu, PyG 2.8.1, FP32, four PyTorch threads and zero loader workers. The full reference profile uses three warm repetitions per measured stage. The median and p95 for individual stages are calculated independently. The first reference loader construction took 814.427 ms, spatial and shared-input construction took 74.891 ms, temporal construction took 60.857 ms and the first aligned history took 5,521.959 ms. Warm model inference includes the current projection and the temporal computation.

| Cutoff minute | Full inference, median / p95 (ms) | Autograd forward, median / p95 (ms) | Backward alone, median / p95 (ms) | Peak process working set (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 29.838 / 30.386 | 25.635 / 29.927 | 18.150 / 28.213 | 854.6 |
| 26 | 494.993 / 514.894 | 538.110 / 796.453 | 1045.899 / 1052.339 | 1,758.9 |
| 11,580 | 2692.519 / 2695.070 | 2585.756 / 2618.533 | 5798.648 / 5805.953 | 2,629.3 |

Independent batch inference took 596.456 / 658.223 ms median / p95 and reached 1,739.8 MiB. The measurements used randomly initialized modules in evaluation mode and a synthetic diagnostic objective on eight channels for backward. Inference and autograd used separate processes, with the 2 GiB guard applied before loading each graph and its history. Initial additional checks after graph allocation stopped several attempts. The subsequent isolated runs completed the full-graph inference and backward checks. The dense optimization comparison used a bounded subset after the full-graph attempt hit the memory guard.

| Reference minute 11,580 | Median (ms) | p95 (ms) |
| --- | ---: | ---: |
| History snapshot retrieval | 5630.030 | 5752.108 |
| Candidate-run and station alignment | 24.899 | 25.326 |
| Historical categorical gathering | 11.088 | 11.180 |
| Shared historical projection | 315.765 | 317.805 |
| Recent GD-TCN | 1394.407 | 1408.579 |
| Daily GD-TCN | 502.008 | 514.639 |
| Weekly GD-TCN | 138.811 | 140.461 |
| Irregular event recurrence | 224.945 | 225.537 |
| Adaptive branch fusion | 20.380 | 22.329 |
| Complete model inference | 2692.519 | 2695.070 |

Restricting historical train features to current runs reduced the per-position rows from 34,979 to 20,962. Reuse reduced the 28 branch requests to 27 frozen snapshot reads. Warm history preparation measured 5772.595 / 5920.238 ms median / p95 for bounded gathering with reuse, 5461.799 / 5512.331 ms with unrestricted feature gathering and reuse, and 5694.240 / 5752.086 ms with bounded gathering and repeat retrieval. The reference comparison shows lower materialized row counts and read counts. The latency measurements were dominated by frozen node snapshot retrieval and did not establish a wall-clock speedup.

At minute 11,580, the implementation estimates 28.61B MACs for regular convolutions, 3.48B for historical projection, 3.20B for the event recurrence and 5.90M for scoring available branches and combining the masked readouts. Task 7's respective reference estimates were 30.46B, 3.34B and 3.20B. All-masked skipping and removal of wholly absent rows lower convolution work. Projection processes the full grids of retained sequences, which include masked positions, whereas Task 7's projection estimate counts present rows. Event affine work follows the available event positions. The reference aligned history occupies 69.61 MiB, and summed FP32 projected history across branches is 78.28 MiB. These are tensor payloads and MAC estimates. Kernel workspaces and process memory are measured separately.

The reference autograd pass reported 1,801.6 MiB across all save requests, backed by 1,191.7 MiB of distinct tensor storage. The first measure can count tensors more than once. The second includes shared inputs and weights held by autograd. Both differ from peak process working set.

The dense comparison replayed all history positions for 192 current runs and 192 stations from minute 11,580. Optimized and dense outputs matched at the stated FP32 tolerances. The dense baseline took 221.496 / 229.586 ms median / p95, skipping entirely unavailable branches took 205.926 / 214.007 ms, and combining that with row compaction took 194.208 / 200.165 ms. Automated tests also compared gradients and controlled dropout masks.

## Integrity and working tree

The initial and final integrity checks verified the physical and logical fingerprints of all 35 production tables, five raw file hashes, the approved diagram, and all pinned configurations, metadata and validation reports. The 20 recorded specification, configuration, architecture and Task 8 file hashes matched. The release remains `dhstgn-data-rstgcn-v1`, accepted and frozen. [Freeze manifest](../../configs/data_layer_release.json)

New production files are `temporal_history.py`, `gd_tcn.py`, `event_temporal_encoder.py` and `temporal_encoder.py` under `src/learning/models/`. Existing `graph_loader.py` and `dynamic_graph.py` gained the node-only snapshot path. Validation added `tests/test_temporal_encoder.py`, `scripts/profile_temporal_encoder.py` and these two reports. The project status documents are `PROGRESS.md`, `PROJECT_CONTEXT.md` and `DEVELOPMENT_PLAN.md`. [Machine-readable file inventory](task9_temporal_encoder_report.json) · [Progress log](../../PROGRESS.md)

Git remains on `main` at `5420507`. The index is empty. The three existing unstaged status documents and eight pre-existing untracked Task 8 paths are present alongside the Task 9 work. The model runs were diagnostic and used the existing environment.

## Limitations

The CPU results characterize isolated temporal execution on a few frozen snapshots. Full-model runtime, training memory, department CUDA, and baseline protocol parity remain unverified. Supervision retrieval remains a separate potential training bottleneck. Weekly evidence is limited to station histories. Strict historical forecasting validity, independent departure provenance and physical dwell supervision remain unavailable or unverified. Repeated forecast correlation and conditional graph relationships remain scientific limitations. The 15-position recent sensitivity, predictive distribution fit and realized-cohort effects await later experiments.
