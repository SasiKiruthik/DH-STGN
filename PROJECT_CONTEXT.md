# DH-STGN — project context
Tasks 1–15D are complete and formally accepted as of 16 December 2026. Departmental GPU migration is complete. Final-year B.E. CSE project, College of Engineering Guindy, Anna University.

## Data & Preparation release

The user accepted Tasks 1–5 and froze `dhstgn-data-rstgcn-v1` on 11 December 2026. The frozen release includes all 35 production Parquet tables, the chronological split, station and train horizons, severe-delay threshold, feature definitions, normalization parameters, and graph settings. RSTGCN September 2024 remains the sole dataset. The approved architecture, four prediction heads, and Passenger and Admin application deliverables remain in force. [Release manifest](configs/data_layer_release.json)

## Task 6 CPU compatibility

Task 6 is accepted and complete. The user accepted the CPU PyTorch/PyG input interface on 11 December 2026 after reviewing the validation report, tensor input contract and progress log. All 95 tests passed, 13 real graph snapshots reconciled, and synthetic and real HGTConv forward/backward checks passed. The project environment passed `pip check`. [Task 6 validation](reports/learning/task6_environment_report.md) · [Tensor input contract](reports/learning/tensor_input_contract.md)

## Task 7 mathematical design

Task 7 is complete and was formally accepted on 12 December 2026, including the final review refinements. The accepted design covers type-specific inputs and embeddings, edge-aware SHGT, multiscale GD-TCN and irregular event encoding, both adaptive fusion stages, four probabilistic heads, the permanent unified dwell mechanism, probability-aware hierarchical consistency, globally normalized objectives and the experimental, evaluation and feasibility protocols. The production count verifies the design estimate of 2,171,943 trainable parameters for RSTGCN reported-delay mode. The 2,180,459 trainable parameters for future adaptive dwell mode remain a design estimate. [Mathematical design](reports/learning/mathematical_design.md) · [Feasibility and review evidence](reports/learning/complexity_and_feasibility.md)

The accepted mathematical specifications, final refinements and initial configurations are the authoritative implementation contract. This dated acceptance records the current status of artifacts prepared for review. Any scientific or architectural change requires separate review. [Acceptance record](PROGRESS.md#task-7-formal-acceptance--2026-12-12) · [Model configuration](configs/model_design.yaml) · [Training configuration](configs/training_initial.yaml)

## Task 8 production spatial encoder

Task 8 was formally accepted on 12 December 2026 after review of the spatial encoder report and machine-readable validation evidence. The shared type-specific input and six edge encoders account for 344,632 trainable parameters. The two sparse SHGT layers account for 841,264, for 1,185,896 in total, exactly matching Task 7. All 113 tests passed, including 18 Task 8 tests. Both layers matched the independent FP32 reference, and five real frozen graphs, an independent two-graph batch and the frozen release checks passed. [Task 8 review report](reports/learning/task8_spatial_encoder_report.md) · [Validation evidence](reports/learning/task8_spatial_encoder_report.json)

The accepted Task 7 design remains the authoritative implementation contract. Current and historical inputs share the affine → GELU → LayerNorm → presence mask projection. Dropout is authorized only at explicitly approved locations, and the input projection has none. [Mathematical design](reports/learning/mathematical_design.md)

## Task 9 production temporal encoder

Task 9 was formally accepted and completed on 12 December 2026. Strictly pre-issue histories feed recent, daily and weekly causal gated dilated convolutions and an irregular elapsed-time recurrence. Masked branch weighting returns embeddings in current candidate-run and station order. The temporal encoder shares Task 8's input projection and adds 659,844 parameters, for 1,845,740 unique Tasks 8–9 parameters. Acceptance covers the 129 passing tests, independent FP32 reference agreement, full forward and backward checks at three frozen cutoffs, independent two-graph batching, bounded CPU profiling and frozen release integrity. [Acceptance record](PROGRESS.md#task-9-formal-acceptance--2026-12-12) · [Task 9 review report](reports/learning/task9_temporal_encoder_report.md) · [Validation evidence](reports/learning/task9_temporal_encoder_report.json)

The dense optimization comparison used a subset of 192 runs and 192 stations. The weekly station branch executed at the reference cutoff, while weekly histories for current train runs were entirely masked.

## Task 10 production adaptive spatial-temporal fusion

Task 10 was formally accepted on 12 December 2026. Tasks 1–10 are accepted and complete. The integrated encoder shares one current-input projection per pass across the spatial and temporal paths. Its 66,304 trainable parameters bring the unique Tasks 8–10 total to 1,912,044, exactly matching Task 7. The accepted evidence includes 140 passing tests, independent FP32 reference agreement, full integrated forward and backward diagnostics at four frozen cutoffs, independent two-graph batching and frozen-release integrity. [Acceptance record](PROGRESS.md#task-10-formal-acceptance--2026-12-12) · [Task 10 report](reports/learning/task10_spatial_temporal_fusion_report.md) · [Validation evidence](reports/learning/task10_spatial_temporal_fusion_report.json)

The CPU timings and process working set describe bounded evaluation-mode diagnostics. Actual full-model runtime and training memory, department CUDA compatibility, baseline parity, supervision throughput and the documented scientific limitations remain open.

## Task 11 production adaptive bidirectional hierarchical fusion

Task 11 was formally accepted on 12 December 2026. Tasks 1–11 are accepted and complete. The hierarchy follows the Task 7 equations, updates both directions simultaneously, and jointly normalizes eligible observed and scheduled edge instances. It preserves parallel scheduled occurrences and exact input rows for uncovered destinations. The accepted integration shares differentiable input and edge encoding and preserves the existing encoder interfaces and behavior. Task 11 adds 172,932 parameters for 2,084,976 unique Tasks 8–11 parameters. All 157 tests, both independent references, the A6–A8 switches and the full frozen diagnostics passed. [Acceptance record](PROGRESS.md#task-11-formal-acceptance--2026-12-12) · [Task 11 report](reports/learning/task11_hierarchical_fusion_report.md) · [Validation evidence](reports/learning/task11_hierarchical_fusion_report.json)

The CPU profile used bounded diagnostic execution and preliminary timing samples. Its attention and gate summaries characterize randomly initialized models. Learned operational importance and causal interpretations remain unestablished. The documented training, compatibility, performance and scientific limitations remain open.

## Task 12 production forecast queries and prediction heads

Task 12 was formally accepted on 12 December 2026. Tasks 1–12 are accepted and complete, and 100% of the approved active trainable model architecture is implemented. The model resolves exact scheduled occurrences, preserves parallel visits and returns the four approved heads. Train and station likelihoods preserve their separate observation scales and use FP64 intermediates. RSTGCN departure reuses the arrival distribution with zero additional dwell and zero registered future adaptive dwell parameters. Task 12 adds 86,967 trainable parameters for 2,171,943 unique active parameters, matching Task 7. The accepted evidence includes 179 passing tests, five full frozen forward and backward diagnostics, independent batch equivalence and supervision isolation. [Acceptance record](PROGRESS.md#task-12-formal-acceptance--2026-12-12) · [Task 12 report](reports/learning/task12_prediction_heads_report.md) · [Validation evidence](reports/learning/task12_prediction_heads_report.json)

At Task 12 acceptance, training and CUDA feasibility were pending. The nominal intervals still require empirical calibration. Candidate ETA and ETD use an unverified relative schedule clock, and independent physical dwell and departure provenance remain unavailable. See the Task 14G evidence below for subsequent departmental profiling.

Task 12 acceptance and its Git checkpoint are recorded in commit `1fa8e62e0836a64a3b63a432c15df4e1f86297fa`.

## Task 13 production training objectives

Task 13 was formally accepted on 12 December 2026. The completed implementation covers all accepted Task 7 objectives, complete-cohort consistency with exact membership, training-only inverse multiplicity, fixed global denominators, sampled-update family balance and deterministic per-graph gradient accumulation. The review accepted 204 passing tests and full forward and backward diagnostics at five frozen cutoffs. Task 13 introduced zero trainable parameters. The active model retains 2,171,943 unique trainable parameters and zero registered future adaptive dwell parameters. The permanent unified dwell mechanism retains zero independent departure loss in RSTGCN mode. The accepted adapter change keeps the actual and scheduled target-hour fields exclusively in retrospective supervision for cohort membership verification. Cutoff-known prediction inputs exclude both supervision fields. [Acceptance record](PROGRESS.md#task-13-formal-acceptance-and-pre-gpu-development-freeze--2026-12-12) · [Task 13 report](reports/learning/task13_multitask_objectives_report.md) · [Validation evidence](reports/learning/task13_multitask_objectives_report.json)

## Task 15A acceptance and Task 15B authorization

| Milestone | Status |
| --- | --- |
| Data & Preparation Layer | Complete and frozen |
| Trainable model architecture | Complete |
| Learning objectives | Complete |
| Integrated training pipeline | Tasks 14A–14G accepted, including CUDA validation and recovery within the tested scope |
| Model training | [Task 15A](reports/learning/task15a.md) accepted. [Task 15B](reports/learning/task15b.md) formally accepted for seed 42 |
| Scientific performance evaluation | Pending |
| Application Layer | Deferred until after Pongal |

The accepted [Task 14G evidence](reports/learning/task14g.md) records 229 passing tests, 2,171,943 parameters and all four heads. Task 15A completed 772 training graphs, 193 updates and 3,294 validation graphs in 1,218.085 seconds. Its score was 19.134342172016193 minutes. Task 15B authorizes seed 42 from that checkpoint until eight consecutive non-improvements or epoch 50. Held-out evaluation, baselines and ablations remain unauthorized.

Seed 42 stopped at epoch 28 after eight consecutive non-improvements. Epoch 20 was selected at 13.619717 validation minutes. Preserve best.pt for future authorized evaluation and latest.pt as the terminal state. Task 15C is authorized for fresh seeds 123 then 2026. Never resume seed 42.

Predictive generalization, baseline protocol parity, empirical calibration and controlled ablations remain open. Complete-cohort coverage declines at longer horizons. Realized cohort membership conditions on future arrivals, and repeated forecasts remain dependent. Independent physical dwell and departure provenance, strict historical forecast validity and absolute operational ETA and ETD verification remain unresolved. Weekly historical evidence is limited to stations.

## Approved research direction
Title: Dynamic Heterogeneous Spatio-Temporal Graph Learning for Joint Train-Level and Station-Level Delay Prediction (DH-STGN).
Problem: forecast individual train and station-level delays coherently, with uncertainty, using historical railway operations. Passenger assistance and administrator decision support are intended; this is not a live railway control system.
Sole dataset approved for DH-STGN: the official RSTGCN Indian Railway Network release for September 2024. Preserve both original reported delay labels. The release has no established independent departure-event accuracy. The alternative-data and experimental departure investigations concluded on 10 December 2026. [Final dataset audit](reports/data_audit/FINAL_DATASET_AUDIT.md)
Base research: K. Chowdhury et al., RSTGCN: Railway-Centric Spatio-Temporal Graph Convolutional Network for Train Delay Prediction, IEEE TITS, 2026, DOI 10.1109/TITS.2026.3726308. Repository: https://github.com/KoyenaChowdhury/RSTGCN/. Paper reports 4,735 stations, 3,892 long-distance trains and 17 zones; verify actual release counts locally. RSTGCN forecasts station-wise hourly average arrival delay. Second baseline: X. Wu et al., Spatio-Temporal Feature Extraction for Predicting Large-Scale Train Delay Propagation in High-Speed Railway Networks, IEEE TII, 2025 (GAT-LSTM-GRU-MoE); verify exact reproduction details from paper before implementation.

## Research contributions to investigate
Dynamic heterogeneous train/station graph, sparse graph attention and gated dilated temporal convolution, spatial-temporal fusion, adaptive bidirectional hierarchical fusion, joint probabilistic prediction and probability-aware hierarchical consistency. Novelty and improvements are hypotheses, not established results. See ARCHITECTURE.md for approved blocks.

## Evaluation direction
Compare against RSTGCN, adapted GAT-LSTM-GRU-MoE and independent predictors where feasible, using identical target definitions, horizons and splits for comparable tasks. Report MAE/RMSE, severe-delay F1 and PR-AUC, PICP with nominal coverage and interval width, pinball loss if quantiles are used, cross-level disagreement, inference time and memory. Ablate fusion and consistency components; consider additional ablations after approval. Evaluate simulated interventions with total delay and constraint violations, not claims of real-world causal effects. Report limitations and reproducibility details. Metrics are planned, not measured.

## Environment and constraints
Local development uses `C:\DH-STGN`, VS Code PowerShell, regular Python files and the existing `.venv`. Task 6 verified Python 3.12.2, PyTorch 2.15.0+cpu and PyG 2.8.1 on the i5-1240P laptop with 16 GB RAM and Intel Iris Xe graphics. The CPU validation profile uses four PyTorch threads and zero data-loader workers. The department GPU environment and production model memory needs remain unverified. Git push requires user approval. [CPU profile](configs/learning_cpu.yaml)
Proposed stack (not mandatory): Pandas/Polars, NumPy, PyArrow, PyYAML, pytest; later PyTorch/PyG, Captum, FastAPI, React/TypeScript, Leaflet, SimPy, OR-Tools. Select only necessary libraries and verify compatibility.

## Unresolved decisions

The benchmark remains retrospective and strict historical forecasting validity remains unverified. Strict historical forecasting eligibility in the frozen release is zero. Candidate event dates and feature and label availability depend on the release's timing assumptions. Independent departure provenance and independent physical dwell supervision remain unavailable. Repeated forecasts are correlated, and timetable, run activity and interactions remain conditional proxies. [Frozen handoff](reports/data_audit/learning_phase_handoff.md)

Tasks 8 and 9 measured the spatial and temporal encoders in isolated CPU profiles. Department CUDA compatibility, baseline protocol parity, full-model runtime, training memory and training feasibility remain unverified. The September release supports up to three weekly station history positions and no weekly history for a current candidate run. Predictive distribution suitability, train delay dependence and realized-cohort selection require experimental validation. The Task 6 CPU benchmark measured supervision retrieval, validation and conversion at 600.119 ms median and 645.818 ms p95. This overhead may limit future training throughput. Simulation constraints and map coordinate availability remain open for their respective phases. [Feasibility evidence](reports/learning/complexity_and_feasibility.md) · [Task 8 CPU profile](reports/learning/task8_spatial_encoder_report.md#real-frozen-graphs-and-cpu-profile) · [Task 9 CPU profile](reports/learning/task9_temporal_encoder_report.md#cpu-profiling-and-complexity)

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

## Task 15G - Learning and Prediction Layer freeze, 23 December 2026

Task 15F is formally accepted with its documented limitations. [Final scientific report](reports/learning/task15g_final_scientific_report.md) and [release manifest](configs/learning_layer_release.json) preserve A0, the four prediction heads and the three validation-selected production states. The composite MAE was 14.199969 minutes with sample SD 0.546546. A3 improved every seed's composite without establishing a gating advantage. No held-out model selection or application checkpoint selection occurred. [Release integrity](reports/learning/task15g_integrity.json) records verification. The release is frozen for scientific review. Module 3 remains on hold.

The [interface notes](reports/learning/task15g_interface.md) document the legacy fingerprint boundary. Adding release metadata under configs changes the old all-files directory digest. Use the release verifier here and a separate original workspace for legacy replay.
