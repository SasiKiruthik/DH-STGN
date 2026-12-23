# Implementation roadmap and gates
Tasks 1–15D are accepted and complete. [Frozen release](configs/data_layer_release.json) · [Task 14G handoff](reports/learning/task14g.md) · [Acceptance history](PROGRESS.md)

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

## M. Task 13 production objectives (accepted and complete)

Task 13 was formally accepted on 12 December 2026. Data & Preparation is complete and frozen. The active trainable model architecture and learning objectives are complete with 2,171,943 unique trainable parameters and zero registered future adaptive dwell parameters. The review accepted all 204 tests, including 25 Task 13 tests, and the full forward and backward diagnostics at five frozen cutoffs. Retrospective actual and scheduled target-hour metadata support exact cohort verification outside the cutoff-known prediction path. The diagnostic runs used zero optimizer steps. Model training has not started, and scientific performance evaluation is pending. [Task 13 report](reports/learning/task13_multitask_objectives_report.md) · [Validation evidence](reports/learning/task13_multitask_objectives_report.json)

## N. Task 14 resumption checkpoint

Completed and formally accepted through Task 14G on 14 December 2026. Department GPU migration and bounded pipeline verification are complete. The following sequence records the completed work.

1. Inspect the departmental GPU environment.
2. Verify CUDA and PyTorch/PyG compatibility.
3. Verify frozen dataset and repository integrity.
4. Implement the integrated training pipeline.
5. Verify optimizer-driven learning on a small subset.
6. Validate gradient accumulation, checkpointing and deterministic resumption.
7. Complete GPU memory and throughput profiling, including history preparation, supervision retrieval and FP64 likelihood execution.
8. Complete Task 14 review before full experimental training.

## O. Task 15 and the Application Layer

[Task 15A](reports/learning/task15a.md) was formally accepted after update 193 and full validation. Task 15B authorizes seed 42 only, from epoch 2 through patience eight or epoch 50 under the existing schedule. Task 15C was subsequently approved.

[Task 15B](reports/learning/task15b.md) completed at step 5,404 with all 28 validations. Patience eight selected epoch 20, update 3,860. Task 15B is formally accepted. Task 15C authorizes fresh runs for seeds 123 then 2026 under the locked protocol. Preserve both seed-42 checkpoints. Stop before Task 15D.

Task 15 will cover full model training, validation, testing, baseline comparisons and ablation experiments. The target is to complete training and scientific testing before Pongal 2027, subject to GPU availability and experimental feasibility. Application Layer development remains deferred until after Pongal. The approved architecture, four prediction heads, permanent unified dwell mechanism and Passenger and Admin deliverables continue to govern the roadmap.

Department CUDA and FP64 performance, integrated training feasibility, history and supervision throughput, convergence, predictive accuracy, baseline parity, empirical uncertainty calibration and controlled regularization and architectural ablations remain open. Complete-cohort coverage declines across horizons. Realized future membership conditioning, repeated forecast dependence, independent dwell and departure provenance, strict historical forecast validity, absolute operational ETA and ETD verification and station-only weekly historical evidence remain unresolved or limited as documented. [Unresolved limitations](PROJECT_CONTEXT.md#unresolved-decisions)

## Reproducibility
Keep raw immutable; use relative paths, configuration, seeds, environment/version manifests, dataset hashes and split manifests. Save experiment outputs separately. Record commands, actual test output and limitations in PROGRESS.md. Avoid committing raw datasets, virtual environments, secrets and large checkpoints; review .gitignore before any commit. Do not push without approval.

## Task 15C completed on 15 December 2026

Task 15B is formally accepted. [Task 15C](reports/learning/task15c.md) completed fresh seeds 123 and 2026 sequentially. Selected epochs were 26 of 34 and 14 of 22. The three-seed composite validation MAE averaged 13.937175 minutes with sample SD 0.559790. Preserve all six checkpoints. Review seed 2026 gradient magnitudes before authorizing Task 15D. Task 15C was accepted on 16 December 2026.

## Formal Task 15B and 15C acceptance and gradient review, 16 December 2026

The user accepted the three production runs. Selected epochs and composite validation MAE in minutes were 42 (20, 13.619717), 123 (26, 13.608276) and 2026 (14, 14.583531). Mean 13.937175, sample SD 0.559790. All reached patience eight. Totals were 84 epochs, 16,212 updates, 64,848 training and 276,696 validation graphs. The accepted implementation preserves 2,171,943 trainable parameters and four heads. No reported nonfinite failures. The prior suite passed 229 tests.

The [read-only audit](reports/learning/task15c_gradient_stability_audit.md) reconciled the logs and verified the release and six checkpoints. Seed 2026 showed sustained norm growth from epoch 9. Cause unresolved. Hold Task 15D pending review. Disposable training-only diagnostics are proposed and require separate approval.

## Accepted gradient audit and completed bounded diagnostics, 16 December 2026

The user formally accepted the pre-Task 15D audit. Tasks 15B and 15C remain accepted. [Matched training diagnostics](reports/learning/task15c_gradient_diagnostics.md) used four disposable states and three training groups, with 48 graph forwards, 288 reverse traversals and no optimizer updates. All six production hashes and the frozen release matched before and after. The evidence localizes seed 2026 amplification to the spatial path, particularly the second SHGT attention residual. Its cause during training remains unresolved. Preserve all three selections. No corrective retraining is recommended. Task 15D remains on hold pending separate approval.

## Task 15D held-out evaluation completed on 16 December 2026

The user formally accepted the gradient audit and bounded matched diagnostics. The subsequent Task 15D authorization was limited to the three previously selected states. [Scientific report](reports/learning/task15d_evaluation.md) and [inventory](reports/learning/task15d_inventory.csv) are ready for review. Each seed processed 6,832 graphs. Held-out composite MAE in minutes was 13.856228 for seed 42, 13.913479 for 123 and 14.830200 for 2026. Mean 14.199969, sample SD 0.546546. Keep the SHGT amplification limitation. No causal attribution, independent departure validation, baseline comparison or live accuracy claim. The test outcomes are now observed. Preserve the locked selection and scoring decisions. Stop before subsequent work.

## Task 15D acceptance and Task 15E authorization

Task 15D was formally accepted on 16 December 2026. Preserve the locked test results. Task 15E authorizes only Historical Mean, Persistence and adapted RSTGCN and GAT-LSTM-GRU-MoE comparisons. Standalone LSTM, TCN, HGT and ablations remain deferred.

Task 15E execution is complete and awaits scientific review. The [comparison report](reports/learning/task15e_baseline_comparison.md) documents six sequential fits and two deterministic baselines. DH-STGN had lower mean MAE and RMSE across matched strata. The adapted GAT mixture had lower positive-target MAPE in seven of eight train strata. Exact paper reproduction remains unverified. Task 15F requires separate authorization.

Task 15E is now formally accepted. Task 15F authorizes A1, A3, A8, A9 and A10 only. Option A supersedes the deterministic A10 description. Task 7 A10 uses plain_mean, a fixed one-minute Huber scale without variance matching or uncertainty normalization. All four heads and probabilistic scoring remain active. Reuse locked Task 15D outputs for A0.


## Task 15F completed for review on 23 December 2026

All 15 runs completed. [Study report](reports/learning/task15f_ablation.md) records 367 epochs, 70,831 retained updates and 243 passing tests. A3 reduced composite MAE by 1.153% relative to A0. A10 selected two pre-penalty states. Preserve A0 and await scientific review. Task 15G remains on hold.
