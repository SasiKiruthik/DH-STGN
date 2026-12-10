# DH-STGN — project context
Status snapshot: 2026-12-10. Final-year B.E. CSE project, College of Engineering Guindy, Anna University.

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
Root C:\DH-STGN; VS Code PowerShell, normal .py files, existing `.venv`; local laptop i5-1240P, 16 GB RAM, Intel Iris Xe. PyTorch/PyG planned for model and graph work. Prior synthetic T4 test passed, but not actual training; Colab abandoned. WSL2 exists but not required. HOD indicated departmental cloud access will be provided; request shared scheduled single CUDA GPU, preferably 16 GB VRAM, 16–32 GB RAM and 30–50 GB storage. Allocation and actual model memory needs unverified. Git push only after completion and user approval.
Proposed stack (not mandatory): Pandas/Polars, NumPy, PyArrow, PyYAML, pytest; later PyTorch/PyG, Captum, FastAPI, React/TypeScript, Leaflet, SimPy, OR-Tools. Select only necessary libraries and verify compatibility.

## Unresolved decisions
Absolute event dates and train-run semantics, evidence of historical feature and label availability, station aggregation, prediction horizons and severe threshold, graph relation definitions and snapshot cadence, split dates, uncertainty parameterization and consistency formula, model settings, simulation constraints and map coordinate availability. Resolve from evidence and user approval.
