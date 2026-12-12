# Implementation roadmap and gates
Tasks 1–12 are accepted and complete. The user froze `dhstgn-data-rstgcn-v1` on 11 December 2026 and formally accepted the Task 7 design and Tasks 8–12 on 12 December 2026. Task 13 requires separate authorization. [Release manifest](configs/data_layer_release.json) · [Task 7 acceptance record](PROGRESS.md#task-7-formal-acceptance--2026-12-12) · [Task 8 acceptance record](PROGRESS.md#task-8-formal-acceptance--2026-12-12) · [Task 9 acceptance record](PROGRESS.md#task-9-formal-acceptance--2026-12-12) · [Task 10 acceptance record](PROGRESS.md#task-10-formal-acceptance--2026-12-12) · [Task 11 acceptance record](PROGRESS.md#task-11-formal-acceptance--2026-12-12) · [Task 12 acceptance record](PROGRESS.md#task-12-formal-acceptance--2026-12-12)

## A. Environment and read-only audit (complete)
Verify interpreter and `python -m pip check`; inventory raw files and SHA-256 hashes (streamed), sizes and README. Inspect CSV headers and nested JSON schema with bounded memory; detect encoding, malformed records, nulls, duplicate candidates, date ranges, delay units/signs, identifiers, route ordering and topology endpoints. Distinguish train number from dated train run. Report actual counts and discrepancies from paper. Check whether scheduled/actual timestamps are explicit or reconstructible, including overnight/multi-day journeys; do not invent dates. Assess all four targets, station aggregation, topology joins and potential leakage. Output proposed `scripts/audit_dataset.py` and `reports/data_audit/` machine-readable summary plus human-readable findings; no raw edits. If full scans are expensive, disclose sampling vs full counts. Gate: evidence-based feasibility and user approval.

## B. Preprocessing (Task 2 accepted)
Design canonical schema and validation rules after audit. Preserve original fields or traceable source references. Handle missing labels with masks, not imputed truth. Distinguish genuine severe delays from invalid values; document quarantine rules and counts. Reconstruct timestamps only where supported, handle midnight and multi-day cases, verify delay calculations where possible. Write versioned interim Parquet or suitable format. Tests: malformed rows, duplicates, missing labels, signed delays, rollover and ordering. Gate: reconciled counts, reproducible outputs and approved schema.

Task 2 published the four `rstgcn_v1` Parquet tables after full raw-to-derived reconciliation and a verified deterministic rerun. The user accepted Task 2 before authorizing Task 3. [Production validation](reports/data_audit/preprocessing_report.md)

## C. Feature engineering and split (Task 3 accepted)
Define prediction cutoff and label horizon first. Choose chronological splits based on actual date coverage; prevent label windows crossing boundaries and document permissible historical context. Fit scalers/imputers on training only. Use causal lag/rolling features, scheduled information known at cutoff, topology and operational features only when supported. Headway/dwell/frequency definitions must respect observation availability. Preserve missingness and units. Test with future perturbation: earlier features must not change. Gate: approved feature dictionary, split manifest, leakage tests.

Task 3 published the retrospective feature release under `data/preprocessed/rstgcn_v1/` with the approved hourly split, train-visit target candidates and separate station target membership. The user accepted Task 3 and approved hourly and event-driven issuance for the next three scheduled visits in Task 4. Strict historical forecasting eligibility is zero. [Feature validation](reports/data_audit/feature_engineering_report.md)

## D. Dynamic heterogeneous graph (Task 4 accepted)
Define train and station identity, relation direction and temporal availability using the approved Task 4 specification. Use sparse snapshots, stable index mappings, explicit masks and time-aligned supervision. Validate edge bounds, temporal ordering, isolated nodes, target alignment and memory footprint before release.

Task 4 published six concrete relations, using observed stations, upcoming scheduled occurrences and bounded potential interactions under the approved six-hour observation-age cap. Two staged builds matched. The user accepted Task 4 before authorizing independent validation. [Graph specification](reports/data_audit/graph_specification.md) · [Production validation](reports/data_audit/graph_construction_report.md)

## E. Final Data & Preparation validation (Task 5 accepted and frozen)

Independent checks matched the pinned production population, cutoff-local graph replay, separate supervision, training-only fitting and framework-independent batching contract. The freeze records `accepted_and_frozen` and preserves the three checks that were deferred at acceptance. [Final audit](reports/data_audit/final_data_layer_validation.md) · [Release freeze](configs/data_layer_release.json)

## F. PyTorch/PyG compatibility and model input adapter (Task 6 accepted and complete)

The user accepted Task 6 on 11 December 2026 after reviewing the CPU compatibility report, tensor contract and progress log. The validation passed 95 tests and reconciled 13 real graph snapshots. Synthetic and real HGTConv forward/backward checks passed, and `pip check` found no broken requirements. Validation covered frozen feature and relation layouts, separate train and station supervision, exact hierarchical membership, temporal identity alignment and PyG batching. [Task 6 validation](reports/learning/task6_environment_report.md) · [Tensor input contract](reports/learning/tensor_input_contract.md)

The bounded CPU run measured supervision retrieval, validation and conversion at 600.119 ms median and 645.818 ms p95. This passed the compatibility gate. The latency may limit future training throughput. [CPU benchmark](reports/learning/task6_environment_report.md#cpu-timing-and-memory)

## G. Learning & Prediction mathematical design (Task 7 accepted and complete)

The accepted design specifies type-specific inputs and embeddings, edge-aware SHGT, multiscale GD-TCN and irregular event encoding, adaptive spatial-temporal and bidirectional hierarchical fusion, four probabilistic heads, probability-aware hierarchical consistency and globally normalized objectives. The departure head retains the permanent unified dwell interface with a deterministic zero residual in reported-delay mode and a future independently supervised estimator. The acceptance covers the experimental, evaluation and feasibility protocols and the final review refinements. The standalone checks passed, 95 existing tests passed and the frozen integrity pins matched during design validation. [Design](reports/learning/mathematical_design.md) · [Tensor shapes](reports/learning/model_tensor_shapes.md) · [Dwell specification](reports/learning/unified_dwell_specification.md) · [Experimental protocol](reports/learning/experimental_protocol.md) · [Feasibility report](reports/learning/complexity_and_feasibility.md)

Initial estimates are 2,171,943 trainable parameters in RSTGCN reported-delay mode and 2,180,459 in future adaptive dwell mode. Verify both estimates against the production model when the corresponding modes are implemented. The accepted specifications and initial configurations govern implementation. Proposed scientific or architectural changes require separate review before adoption. [Model configuration](configs/model_design.yaml) · [Training configuration](configs/training_initial.yaml)

## H. Production input representation and SHGT (Task 8 accepted and complete)

The accepted scope has 344,632 input and edge encoding parameters and 841,264 two-layer SHGT parameters, a total of 1,185,896 that exactly matches Task 7. Both layers matched the independent FP32 reference. All 113 automated tests passed, including 18 Task 8 tests. Five real frozen graphs, an independent two-graph batch and all frozen release integrity checks passed. [Task 8 review report](reports/learning/task8_spatial_encoder_report.md) · [Validation evidence](reports/learning/task8_spatial_encoder_report.json)

The accepted Task 7 mathematical design governs implementation. Current and historical inputs share the affine → GELU → LayerNorm → presence mask projection. The input projection has no dropout. SHGT retains dropout at the approved residual-branch locations. [Mathematical design](reports/learning/mathematical_design.md)

## I. Production temporal encoder (Task 9 accepted and complete)

Task 9 was formally accepted on 12 December 2026. It delivers strictly earlier history gathering on the current candidate-run and station axes, three causal GD-TCN branches, irregular elapsed-time recurrence and masked temporal branch weighting. The temporal encoder reuses the Task 8 input projection and supplies ordered train and station embeddings for Task 10. Its 659,844 new parameters bring the unique Tasks 8–9 total to 1,845,740. All 129 tests passed, including 16 Task 9 tests. Independent FP32 reference checks, full forward and backward checks at three frozen cutoffs, independent two-graph batching and frozen release verification passed. The dense optimization comparison used a subset of 192 runs and 192 stations. [Task 9 review report](reports/learning/task9_temporal_encoder_report.md) · [Validation evidence](reports/learning/task9_temporal_encoder_report.json)

## J. Production adaptive spatial-temporal fusion (Task 10 accepted and complete)

Task 10 was formally accepted on 12 December 2026. The integrated encoder uses one shared current-input projection per forward pass and returns ordered 128-dimensional train and station embeddings. The feature gates add 66,304 trainable parameters for 1,912,044 unique Tasks 8–10 parameters, exactly matching Task 7. The accepted evidence covers all 140 passing tests, including 11 Task 10 tests, independent FP32 reference agreement, four full frozen-graph forward and backward diagnostics, independent two-graph evaluation batching and frozen integrity. The CPU measurements characterize bounded evaluation-mode diagnostics. Actual full-model training performance remains unverified. [Task 10 report](reports/learning/task10_spatial_temporal_fusion_report.md) · [Validation evidence](reports/learning/task10_spatial_temporal_fusion_report.json)

## K. Production adaptive bidirectional hierarchical fusion (Task 11 accepted and complete)

Task 11 was formally accepted on 12 December 2026. Both directions use the same original Task 10 rows and jointly normalize observed and scheduled incoming instances by destination. The module adds 172,932 parameters for 2,084,976 unique Tasks 8–11 parameters, in exact agreement with Task 7. The acceptance covers the additive sharing interfaces, 157 passing tests including 17 Task 11 tests, both independent FP32 references, A6–A8 switches, four full frozen forward and backward diagnostics, the independent two-graph batch and frozen integrity. Bounded CPU profiles and randomly initialized attention and gate summaries remain diagnostic evidence. [Task 11 report](reports/learning/task11_hierarchical_fusion_report.md) · [Validation evidence](reports/learning/task11_hierarchical_fusion_report.json)

## L. Production forecast queries and prediction heads (Task 12 accepted and complete)

Task 12 was formally accepted on 12 December 2026, completing 100% of the approved active trainable architecture. The integrated model accepts cutoff-known issued forecasts and returns the four approved heads. Its 86,967 new parameters bring the active total to 2,171,943 unique parameters, matching Task 7. The review accepted the exact occurrence join, the separate train and station likelihoods, the permanent RSTGCN departure mechanism, the severe-delay boundary, all 179 passing tests, five full frozen diagnostics, batching and supervision isolation. Predictive accuracy remains unverified. [Task 12 report](reports/learning/task12_prediction_heads_report.md) · [Validation evidence](reports/learning/task12_prediction_heads_report.json)

## M. Task 13 and later phases (awaiting authorization)

The user approved the following execution plan.

1. Complete Task 12 formal acceptance and its Git checkpoint. Acceptance is recorded and the checkpoint remains pending.
2. Complete Task 13 implementation, validation and formal acceptance after separate authorization.
3. Pause development after Task 13 until departmental GPU access becomes available.
4. Resume Task 14 only after separate user authorization.
5. Complete model training and scientific testing before the Pongal 2027 break, subject to GPU availability and experimental feasibility.
6. Defer Application Layer development until after Pongal.

Task 13 covers Probability-Aware Hierarchical Consistency Loss and Multi-Task Objectives. Task 14 must profile history preparation and supervision retrieval and verify FP64 likelihood GPU compatibility and performance. Full training feasibility, department CUDA compatibility and baseline protocol parity remain open. Current CPU timings use random initialization and bounded diagnostics.

Independent physical dwell and departure provenance remain unavailable. Strict historical forecasting validity remains unverified, weekly evidence is limited to stations, nominal intervals still require empirical calibration, and candidate ETA and ETD use an unverified relative schedule clock. The approved architecture, four prediction heads and Passenger and Admin application deliverables continue to govern the roadmap.

## Reproducibility
Keep raw immutable; use relative paths, configuration, seeds, environment/version manifests, dataset hashes and split manifests. Save experiment outputs separately. Record commands, actual test output and limitations in PROGRESS.md. Avoid committing raw datasets, virtual environments, secrets and large checkpoints; review .gitignore before any commit. Do not push without approval.
