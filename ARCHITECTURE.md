# Approved architecture
Authority: docs/DH-STGN_Architecture.webp, latest user-approved diagram (original DH-STGN_Architecture(2).webp, Dec 9 2026). Earlier diagrams are superseded. This document transcribes the blocks and clarifies implementation boundaries.

## 1. Data & Preparation Layer
RSTGCN Dataset (train & station records; scheduled & actual times; delay information; railway topology) → Data Preprocessing (cleaning & validation; timestamp reconstruction; missing value handling; outlier treatment) → Feature Engineering (temporal, spatial, operational features) → Graph Construction (dynamic heterogeneous graph; multi-relation edges; train–station nodes).
These are intended inputs, not a guarantee that each field exists in the release.

## 2. Learning & Prediction Layer
Input Representation: train node features, station node features, edge features, temporal embeddings, type embeddings.
Parallel branches: Sparse Graph Transformer (SHGT; spatial/relational learning) and Gated Dilated TCN (GD-TCN; temporal learning).
Both feed Spatial-Temporal Fusion → Adaptive Bidirectional Hierarchical Fusion → Probabilistic Multi-Task Heads:
1. Train Arrival Delay
2. Station Delay
3. Departure Delay
4. Severe Delay Probability
Heads feed Probability-Aware Hierarchical Consistency Loss. This is a training objective with gradients through the relevant differentiable model components, not a postprocessing or inference stage. Exact formula and uncertainty weighting are not approved yet. Do not substitute HGTConv alone for the finalized SHGT design without discussion.

## 3. Application Layer
Explainability Module (XAI): feature attribution, influential stations/trains, delay propagation analysis → Passenger Panel: delay forecast, estimated arrival & departure, prediction with uncertainty, connection assessment, alternative suggestions.
Railway Intelligence Module: train movement simulation, disruption simulation, intervention optimization, network monitoring → Admin Panel: network-level monitoring, risk alerts, animated train movement, disruption analysis, optimized rescheduling.
Historical replay and what-if scenarios are planned. Forecasts and simulated outcomes must be clearly differentiated from observations. No live GPS or real operational control is assumed. Explanations are model attributions, not proven causal explanations.

## Interfaces to design after audit (proposed)
Canonical event records with stable train-run and station identifiers, event order, scheduled/observed times or delay fields, availability masks and explicit units. Graph snapshots or sampled subgraphs with typed node/edge tensors, timestamps, history windows, labels and masks. Station targets must aggregate compatible train arrival events in the same defined window; no-arrival windows must not silently become zero delay. Train arrival/departure labels must be verified independently. Severe-delay threshold and probabilistic output representation require approval. Exact schemas, relation types, dimensions and horizons remain open.
