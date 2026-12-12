# DH-STGN — project context
Status snapshot: 2026-12-11. Final-year B.E. CSE project, College of Engineering Guindy, Anna University.

## Data & Preparation release

The user accepted Tasks 1–5 and froze `dhstgn-data-rstgcn-v1` on 11 December 2026. The frozen release includes all 35 production Parquet tables, the chronological split, station and train horizons, severe-delay threshold, feature definitions, normalization parameters, and graph settings. RSTGCN September 2024 remains the sole dataset. The approved architecture, four prediction heads, and Passenger and Admin application deliverables remain in force. [Release manifest](configs/data_layer_release.json)

## Task 6 CPU compatibility

Task 6 is accepted and complete. The user accepted the CPU PyTorch/PyG input interface on 11 December 2026 after reviewing the validation report, tensor input contract and progress log. All 95 tests passed, 13 real graph snapshots reconciled, and synthetic and real HGTConv forward/backward checks passed. The project environment passed `pip check`. [Task 6 validation](reports/learning/task6_environment_report.md) · [Tensor input contract](reports/learning/tensor_input_contract.md)

## Task 7 mathematical design

Task 7 design is complete and awaiting review. The specification and standalone checks cover the input representation, SHGT, the four temporal branches, both fusions, four probabilistic heads, unified dwell equations and the training objective. The initial RSTGCN design counts 2,171,943 trainable parameters. The 95 existing tests and frozen integrity checks passed. Task 8 awaits separate authorization for the production input representation and SHGT implementation. [Mathematical design](reports/learning/mathematical_design.md) · [Feasibility and review evidence](reports/learning/complexity_and_feasibility.md)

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

The benchmark remains retrospective and strict historical forecasting eligibility is zero. Candidate event dates and feature and label availability depend on the release's timing assumptions. Independent departure provenance remains unavailable. Repeated forecasts are correlated, and timetable, run activity and interactions remain conditional proxies. [Frozen handoff](reports/data_audit/learning_phase_handoff.md)

Department CUDA validation, baseline protocol parity and full-model training resource measurements remain pending. The September release supports up to three weekly station history positions and no weekly history for a current candidate run. Predictive distribution suitability, train delay dependence and realized-cohort selection require experimental validation. The Task 6 CPU benchmark measured supervision retrieval, validation and conversion at 600.119 ms median and 645.818 ms p95. This latency may limit future training throughput. Simulation constraints and map coordinate availability remain open for their respective phases. [Feasibility evidence](reports/learning/complexity_and_feasibility.md)
