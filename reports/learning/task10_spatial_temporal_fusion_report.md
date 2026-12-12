# DH-STGN Task 10 production adaptive spatial-temporal fusion

Task 10 is complete and awaiting review as of 12 December 2026. It combines the accepted spatial and temporal node representations into ordered train and station embeddings for Task 11 once separately authorized. The implementation follows Section 4 of the accepted Task 7 specification and uses the frozen RSTGCN September 2024 release. [Mathematical design](mathematical_design.md) · [Tensor shapes](model_tensor_shapes.md)

## Equations and interface

For node type \(v\), the gate and output are

\[
\gamma_v=\sigma\big(W_v[S_v;T_v]+b_v\big),\qquad
F_v=\mathrm{LN}_v\big(\gamma_v\odot S_v+(1-\gamma_v)\odot T_v\big).
\]

Train and station have separate affine gates and affine LayerNorm modules. Both gate biases initialize to zero. The accepted LayerNorm epsilon is `1e-5`. The node presence mask applies after normalization so a learned normalization bias cannot populate absent rows. The accepted temporal fallback supplies the shared current projection for a node without available history.

| Tensor | Per-type shape |
| --- | --- |
| Spatial and temporal input | `[N_v, 128]` each |
| Concatenated gate input | `[N_v, 256]` |
| Gate and fused output | `[N_v, 128]` each |
| Presence mask | `[N_v]` |

`SpatialTemporalFusion` takes the spatial and temporal dictionaries and the source `GraphInput` or `GraphBatch` for each. The production encoders return rows in their source graph order. The boundary checks node types, row counts, floating dtype and device compatibility, and compares snapshot or sample identities, global indices, masks and batch boundaries when graph objects differ. The fusion is row-local. It supports empty types and returns the original row order. Optional diagnostics report a detached gate mean and fractions at or below `0.01` and at or above `0.99` over present rows.

`SpatialTemporalEncoder` integrates the accepted encoders and owns the fusion module. It computes the current input projection once and supplies the same tensors to both paths. Historical projection still uses the same Task 8 module. The existing spatial and temporal `forward` signatures retain their behavior through additive projected-input methods. The integrated module ends with the fused representations.

## Parameter reconciliation

| Component | Train | Station | Total |
| --- | ---: | ---: | ---: |
| Gate weights | 32,768 | 32,768 | 65,536 |
| Gate bias | 128 | 128 | 256 |
| LayerNorm scale and bias | 256 | 256 | 512 |
| Task 10 | 33,152 | 33,152 | **66,304** |

The unique combined total is **1,912,044**, including **1,845,740** accepted Task 8 and Task 9 parameters. Parameter identity checks found one registered copy of the shared input projection. The counts match Task 7.

## Mathematical and automated validation

The independent reference computes the two halves of the affine score separately and expands normalization into its row mean, population variance and affine transform. FP32 comparison used absolute tolerance `3e-6` and relative tolerance `3e-5` for differences in arithmetic order. Focused tests exercised feature-wise weighting, balanced and dominant gates, logits up to approximately \(\pm3\times10^{38}\), empty and absent rows, identity and dtype rejection, gradients, equivariance, batch isolation, deterministic evaluation and a temporary state-dictionary round trip. The integrated path matched separate execution of the accepted encoders. The test traced both station paths independently back to the shared projection weights.

The full suite passed **140 tests in 31.64 seconds**, including all 129 previous tests and 11 Task 10 tests. PyTorch emitted one existing TorchScript deprecation warning.

## CPU methodology

The profiler uses the existing FP32 CPU environment with four PyTorch threads and zero data-loader workers. It checks the 2 GiB available-memory guard before graph loading. Each bounded invocation loads and validates its frozen inputs, prepares history and releases the loader before measuring model execution. Integrated inference and backward run in separate processes. Inference uses evaluation mode. Backward uses randomly initialized evaluation-mode modules and a synthetic objective on the first eight output features. Model timings exclude graph and history preparation, and backward timings exclude objective construction. Peak working set covers each process lifetime.

Fusion-only measurements use the encoded latents from each full graph. The dense gate computes \(N\times256\times128\) multiply–accumulates, with \(O(N\times128)\) additional feature-wise arithmetic and normalization. At the 6,076-node reference graph, that is **199,098,368 MACs**, consistent with the Task 7 estimate of approximately **0.20B**. [Task 7 feasibility estimate](complexity_and_feasibility.md)

## Frozen integration and CPU measurements

Full integrated inference and backward checks passed at all four cutoffs. The loader and history contract reconciled current global indices and sample identity. The spatial, temporal and fused embeddings retained current node order and width 128. For the rows shown under fallback, the temporal representation matched the current projection exactly.

| Cutoff minute | Current runs / stations | Directed edge instances | No-history fallback runs / stations |
| ---: | ---: | ---: | ---: |
| 0 | 0 / 4,735 | 18,672 | 0 / 4,735 |
| 26 | 6 / 4,735 | 18,728 | 1 / 0 |
| 11,580 | 1,341 / 4,735 | 33,716 | 0 / 0 |
| 11,880 | 1,269 / 4,735 | 30,746 | 0 / 0 |

The backward diagnostic produced finite gradients for the exercised paths. All 17 shared-projection parameter tensors, 12 edge-encoding tensors, 104 SHGT layer tensors, 51 temporal tensors and eight fusion tensors received nonzero gradients at both hourly training cutoffs. The early minute-zero graph exercised the shared current projection and spatial path, with no temporal parameter activity because all histories were empty. The irregular minute-26 graph exercised 29 temporal parameter tensors.

Every latency below is the median / p95 in milliseconds over three warm repetitions per phase. Peaks are working set in MiB for the forward process including the fusion-only diagnostic, and the separate integrated backward process.

| Cutoff | Fusion inference | Fusion autograd forward | Fusion backward | Integrated inference | Integrated autograd forward | Integrated backward | Forward / backward peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7.347 / 7.360 | 5.577 / 6.234 | 9.265 / 10.444 | 85.120 / 86.363 | 91.833 / 92.316 | 156.816 / 171.064 | 867 / 982.5 |
| 26 | 6.088 / 6.701 | 7.534 / 8.315 | 8.804 / 9.431 | 370.203 / 379.091 | 348.059 / 353.398 | 660.142 / 671.362 | 1,643.6 / 1,971.5 |
| 11,580 | 8.124 / 8.189 | 7.181 / 7.660 | 11.481 / 12.999 | 1447.149 / 1506.442 | 1518.934 / 1585.657 | 3284.980 / 3323.657 | 1,962.8 / 3,078 |
| 11,880 | 6.843 / 7.209 | 7.450 / 7.915 | 10.215 / 10.940 | 1366.609 / 1366.721 | 1451.406 / 1541.253 | 3261.773 / 3291.877 | 1,875.1 / 3,014.9 |

Batching minutes 0 and 26 produced train `[6,128]` and station `[9470,128]` embeddings that matched separate evaluation. Integrated batch inference was **437.398 / 445.400 ms** median / p95 over three repetitions. Its peak process working set was **1,766.7 MiB**. The full-size inference, backward and independent batch checks completed under the available-memory guard.

Separate gradient confirmation runs at minutes 11,580 and 11,880 checked every exercised spatial edge parameter. The highest working set across all processes was **3,143.0 MiB** during the minute 11,580 confirmation. The three-repetition timing series are reported above. [Machine-readable evidence](task10_spatial_temporal_fusion_report.json)

## Integrity and working tree

The preflight and final checks matched the physical and logical fingerprints of all 35 frozen production tables, all five raw hashes, the authoritative architecture and all pinned metadata, configurations and validation reports. `dhstgn-data-rstgcn-v1` remains accepted and frozen. Dependency integrity and the Git whitespace check passed.

The starting branch was `main` at `33f30eff23387c5835bddf7e4dd5d93f548785f4` with a clean working tree. Among the 57 protected starting files hashed, the only changes were the additive projected-input methods in `spatial_encoder.py` and `temporal_encoder.py`. The Task 7 specifications, configurations and accepted Task 8 and Task 9 evidence hashes matched. The full regression suite included all prior spatial and temporal tests.

Task 10 adds `spatial_temporal_fusion.py`, `test_spatial_temporal_fusion.py`, `profile_spatial_temporal_fusion.py` and the two review reports. The two encoder files and the three status documents are modified tracked paths. Git remains at the starting commit with an empty index. [Progress log](../../PROGRESS.md) · [Machine-readable file inventory](task10_spatial_temporal_fusion_report.json)

## Limitations

The local measurements cover the spatial, temporal and fusion components on bounded context and training snapshots. Full-model runtime, training memory and department CUDA compatibility remain unverified. Baseline protocol parity and supervision throughput remain open. The frozen release has station-only weekly evidence, unverified strict historical forecasting validity and unavailable independent physical dwell supervision. Existing caveats on repeated forecasts and conditional graph relationships still apply.
