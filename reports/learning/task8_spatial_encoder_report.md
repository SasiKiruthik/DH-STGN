# DH-STGN Task 8 production spatial encoder

The implementation covers the shared input representation, six relation-specific edge encoders and two edge-aware SHGT layers. It consumes the accepted Task 6 graph tensors and uses the accepted Task 7 specification and initial configuration. [Mathematical design](mathematical_design.md) · [Input contract](tensor_input_contract.md) · [Model configuration](../../configs/model_design.yaml)

## Projection and interface

The user clarified the Task 8 §4 inconsistency before implementation. Current and historical inputs both use **affine → GELU → LayerNorm → presence mask**, sharing projector, normalization and embedding parameters. The accepted input equation remains unchanged. Dropout 0.1 is used only at the two specified SHGT residual branches within this scope.

| Node type | Numerical input | Concatenation | Spatial output |
| --- | --- | --- | --- |
| Train | \([N_T,96]\) | \([N_T,152]\) | \([N_T,128]\) |
| Station | \([N_S,101]\) | \([N_S,173]\) | \([N_S,128]\) |

The concatenations retain the frozen numeric values and their encoded mask channels, then the categorical embeddings in accepted order, the type embedding and the elapsed-position embedding. The elapsed affine maps \([\sin(2\pi l/1440),\cos(2\pi l/1440),\log(1+l)/\log(43201)]\) to eight values. Current inputs use \(l=0\). Category zero starts at zero and can receive gradients. Schedule occurrences and candidate-run identities are indexing metadata.

`SpatialEncoder.from_release(root)` constructs the module. Call it with a `GraphInput` or its PyG graph, including an independent Task 6 batch. It returns one tensor per node type in graph-store row order. `InputRepresentation.project_snapshot(snapshot, issue_minute=...)` projects a strictly earlier snapshot with its own category sidecars. `project_history` also accepts aligned \([L_b,N_v,d_{\rm numeric}]\) tensors, per-position categorical indices and presence masks of shape \([L_b,N_v]\), and increasing strictly negative int64 minute offsets. Callers keep alignment on candidate-run or station IDs and can restrict the train axis to current runs before projection. The shape checks reject broadcasting a current category vector over the historical positions.

## Edge encoding and sparse attention

Each edge encoder computes \(\operatorname{GELU}(W_r a_e+b_r)\) on its relation's frozen width of 5 or 12 and returns \([E_r,32]\), including \([0,32]\) for an empty relation. It preserves edge order. The original \([2,E_r]\) int64 endpoints, masks, station step and scheduled visit IDs remain on the graph, indexed by the same edge rows.

| Edge tensor | Raw width | Encoded width |
| --- | ---: | ---: |
| `connected_to` | 5 | 32 |
| `latest_observed_at` | 5 | 32 |
| `scheduled_to_visit` | 12 | 32 |
| `observed_train` | 5 | 32 |
| `scheduled_train` | 12 | 32 |
| `potential_interaction` | 12 | 32 |

Each SHGT layer forms bias-free type-specific queries and relation-specific keys and values of shape \([N,4,32]\) on node stores before gathering by edge. Per-edge logits and messages are

\[
s_{ek}=\frac{q_{ik}^{\mathsf{T}}k_{rjk}}{\sqrt{32}} + (u^E_{r,k})^\mathsf{T}g_e+b_{r,k},
\qquad m_{ek}=v_{rjk}+W^M_{r,k}g_e .
\]

For each destination type, the implementation joins logits and destination indices across incoming relations. A detached segment maximum stabilizes exponentiation. Destination index-add reductions compute the denominator and aggregate weighted messages. All eligible edge instances, including parallel scheduled visits, participate in one normalization per destination and head. Edges incident to absent rows contribute zero. A destination with no eligible incoming edges gets an exactly zero projected message, including its projection bias.

The two independently parameterized layers each apply attention projection and dropout, residual and LayerNorm, then a \(128\to256\to128\) GELU feedforward path with dropout, residual and LayerNorm. Final presence masking keeps padded output rows zero. Isolated present nodes still take the residual and feedforward paths. Diagnostics can explicitly return edge-aligned \([E_r,4]\) weights from `SHGTLayer.attention_updates`. These are internal attention weights for inspection. Ordinary spatial forward returns only node features. The encoder does not retrieve labels or realized cohort members.

## Parameter inventory

All figures are exact counts from the production modules in this scope.

| Component | Trainable parameters |
| --- | ---: |
| Train service and current station embeddings | 111,808 + 36,624 |
| Station code, zone, weekday and hour embeddings | 151,552 + 144 + 64 + 200 |
| Node type embedding and elapsed affine | 16 + 32 |
| Node affines and LayerNorms | 42,368 |
| Six edge encoders | 1,824 |
| **Input and edge subtotal** | **344,632** |
| Per SHGT layer, queries / keys / values | 32,768 / 98,304 / 98,304 |
| Per SHGT layer, edge scores / edge values / relation biases | 768 / 24,576 / 24 |
| Per SHGT layer, output / feedforward / norms | 33,024 / 131,840 / 1,024 |
| **Two-layer SHGT subtotal** | **841,264** |
| **Total** | **1,185,896** |

## Sparse complexity

For \(N_T,N_S\) nodes, \(N=N_T+N_S\), \(E=\sum_r E_r\), hidden width \(D=128\), heads \(K=4\), edge width \(G=32\) and feedforward width \(F=256\), current projection uses \(D(152N_T+173N_S)+24\) MACs. Edge encoding uses \(\sum_r E_r d_{e,r}G\). Per layer, queries and output cost at most \(2ND^2\), keys and values cost \(2D^2\sum_{r:E_r>0}N_{\rm src,r}\), edge scores and messages cost \(E[D+G(K+D)]\), weighted aggregation costs \(ED\), and feedforward costs \(2NDF\). The segment maximum and denominator use \(O(EK+NK)\) operations. These quantities follow the Task 7 reference. Empty relations skip their key, value and edge-message projections.

Each relation reuses its node projections across edges. Both layers reuse one encoded edge tensor per relation. The implementation concatenates \([E_r,K]\) logits and destinations by destination type, and accumulates per-relation messages directly into node tensors. It allocates no node-pair attention matrix. Main activation and working tensor terms are \(O(ND+NF+EG+EK+ED+D\sum_r N_{\rm src,r})\), with autograd retaining operands for the two layers during backward. The machine-readable report records representative tensor payloads and MAC counts. Process working set includes framework, loader, temporaries and retained allocator memory.

## Real frozen graphs and CPU profile

Five audited context and training snapshots passed FP32 inference and disposable forward/backward checks on four CPU threads. The randomly initialized model used a diagnostic objective on the first eight output channels. All six relation stores, frozen input rows and original identity ordering reconciled. The training graphs supplied finite gradients for all 133 parameter tensors. Few or zero train rows skip unused relation parameters and preserve finite gradients on the active paths.

| Cutoff min | Family and partition | Train / station rows | Edges | Inference median / p95 ms | Backward median / p95 ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Hourly context | 0 / 4,735 | 18,672 | 145.914 / 156.872 | 320.714 / 516.556 |
| 6 | Event context | 1 / 4,735 | 18,680 | 154.101 / 160.645 | 335.881 / 369.453 |
| 11,580 | Hourly training | 1,341 / 4,735 | 33,716 | 242.972 / 248.662 | 518.728 / 589.816 |
| 11,880 | Hourly training | 1,269 / 4,735 | 30,746 | 208.035 / 216.665 | 511.427 / 516.223 |
| 14,821 | Event training | 1,247 / 4,735 | 30,430 | 200.980 / 209.379 | 489.265 / 534.977 |

At minute 11,880, scheduled visit IDs 18,554 and 18,556 form a real parallel scheduled pair. Both edge rows retain their separate identities.

| Stage at minute 11,580 | Median ms | P95 ms |
| --- | ---: | ---: |
| Warm snapshot retrieval | 44.322 | 47.640 |
| Graph conversion | 23.056 | 24.882 |
| Node input projection | 11.148 | 12.082 |
| Edge encoding | 4.696 | 5.285 |
| SHGT layer 1 | 103.962 | 107.565 |
| SHGT layer 2 | 105.186 | 112.890 |
| Full inference forward | 242.972 | 248.662 |
| Full autograd forward | 350.599 | 366.287 |
| Backward alone | 518.728 | 589.816 |

Each repeated timing uses five wall-clock samples, with p95 obtained from linear interpolation. Inference stages have a preceding evaluation pass and run under inference mode. Individual layer timings use precomputed inputs and edge embeddings. Full forwards include those computations. The backward timing starts after its objective is constructed and excludes the forward pass. Cold initialization and the first retrieval at each cutoff are single measurements; process-cold timings may benefit from the OS file cache. Across the five cases, cold model construction ranged from 86.663 to 137.559 ms, loader initialization from 698.915 to 1,013.846 ms and first snapshot retrieval from 705.957 to 1,110.000 ms.

At the 33,716-edge reference, both SHGT layers account for 2,691,275,776 estimated forward MACs, consistent with the Task 7 estimate of about 2.69B. Input and edge encoding bring the scoped forward total to 2,830,381,784 MACs. The graph tensor payload is 5,243,953 bytes. One `[E,4]` FP32 score array is 539,456 bytes, and one `[E,4,32]` FP32 message array is 17,262,592 bytes. These are tensor estimates, separate from the measured 1,745.6 MiB working-set peak for this process. [Machine-readable profile](task8_spatial_encoder_report.json)

The independent batch combined minutes 6 and 11,880. It returned train and station shapes `[1270,128]` and `[9470,128]`. Every edge retained its sample of origin and evaluation-mode outputs agreed with separate inference at FP32 tolerance. Its inference median and p95 were 385.109 and 425.293 ms, with a 1,613.5 MiB process peak.

The existing 2 GiB available-RAM guard blocked the pre-implementation real tests at 980,029,440 bytes and stopped the initial multi-cutoff profile before minute 6 at 1,960,116,224 bytes. Fresh processes profiled the remaining cutoffs with the same guard. An initial batch-only comparison used training-mode dropout. Setting evaluation mode explicitly restored the intended deterministic check on rerun.

## Checks and review gate

- **113 tests passed** in 39.93 s, including 18 Task 8 tests and the 95 existing tests. The run emitted one existing TorchScript deprecation warning. `pip check` found no broken requirements.
- An independent per-destination, instance-by-instance attention reference matched both production layers at FP32 tolerances `atol=3e-6` and `rtol=3e-5`. Tests covered weights and messages across incoming relations, extreme logits, parallel visits, empty neighborhoods, node and edge permutations, batching and supervision isolation. The complete encoder passed backward and the temporary CPU state-dictionary round trip.
- Preflight and review verification matched the physical and logical fingerprints for all 35 frozen Parquet tables, five raw files, the architecture, and all pinned configuration, metadata and validation reports. The accepted Task 7 specifications and initial configurations matched their starting Git versions.

| Change | Files |
| --- | --- |
| Production modules added | `src/learning/models/input_representation.py`, `edge_encoder.py`, `shgt.py`, `spatial_encoder.py` |
| Validation added | `tests/test_spatial_encoder.py`, `scripts/profile_spatial_encoder.py` |
| Review evidence added | `reports/learning/task8_spatial_encoder_report.md`, `task8_spatial_encoder_report.json` |
| Project status updated | `PROGRESS.md`, `PROJECT_CONTEXT.md`, `DEVELOPMENT_PLAN.md` |

The working tree is on `main` at `5420507`. The three status documents are modified and the eight Task 8 files are untracked. The index is empty.

The benchmark is retrospective. Independent dwell supervision, strict historical forecasting validity, baseline parity and department CUDA remain unresolved. Task 6 supervision retrieval remains a potential bottleneck. These timings and working-set peaks apply to the local spatial component and disposable diagnostics. Full-model runtime, training memory and GPU throughput still require integrated profiling.

**Task 8 is complete and awaiting review.** The spatial encoder is ready to provide the shared projection interface for Task 9 once that task is separately authorized.
