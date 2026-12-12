# Implementation roadmap and gates
Tasks 1–6 are accepted and complete. The user froze `dhstgn-data-rstgcn-v1` on 11 December 2026. The Task 7 design is complete and awaiting review. Task 8 requires separate authorization. [Release manifest](configs/data_layer_release.json) · [Task 7 review evidence](reports/learning/complexity_and_feasibility.md)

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

## G. Learning & Prediction mathematical design (Task 7 complete and awaiting review)

Specified type-specific inputs, edge-aware SHGT, separate causal and irregular histories, spatial-temporal and simultaneous bidirectional hierarchy, four probabilistic heads and masked training objectives. The departure head retains the unified dwell interface with deterministic zero residual in reported-delay mode and a future independently supervised estimator. The standalone checks passed, 95 existing tests passed and the frozen integrity pins matched. [Design](reports/learning/mathematical_design.md) · [Tensor shapes](reports/learning/model_tensor_shapes.md) · [Experimental protocol](reports/learning/experimental_protocol.md)

## H. Task 8 and later phases (awaiting authorization)

Task 8 is scoped to production input representation and SHGT after review and separate approval. Later implementation and measurement must verify department CUDA, baseline protocol parity, model memory and computational throughput. The approved architecture, four prediction heads and Passenger and Admin application deliverables continue to govern the roadmap.

Implement approved SHGT and GD-TCN branches, fusion and hierarchy; define probabilistic heads and consistency objective with mathematical review. CPU smoke tests before GPU profiling. Train and compare baselines, run ablations and calibration evaluation. Implement XAI, historical replay, scenario simulator and advisory optimization. Build passenger/admin panels, integrate, test and document. No performance promises.

## Reproducibility
Keep raw immutable; use relative paths, configuration, seeds, environment/version manifests, dataset hashes and split manifests. Save experiment outputs separately. Record commands, actual test output and limitations in PROGRESS.md. Avoid committing raw datasets, virtual environments, secrets and large checkpoints; review .gitignore before any commit. Do not push without approval.
