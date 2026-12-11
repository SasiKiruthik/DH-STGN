# Learning & Prediction handoff

Review and accept the frozen release before opening the Learning phase. The approved architecture, four prediction heads, original reported labels and application deliverables govern subsequent work.

1. Validate the PyTorch/PyG adapter in an approved environment. Convert typed node matrices, categories, relation-local int64 indices, float32 edge attributes and validity masks. Verify empty nodes and edges, HeteroData relation shapes, typed batching offsets, target gathering, run-presence remapping and CPU tensor compatibility.
2. Set evaluation cohorts, family weighting, stop-step and hourly horizons, and baseline adaptations. Hourly and event-driven cohorts overlap. Repeated forecasts are correlated.
3. Select temporal sequence lengths, neural dimensions and uncertainty representation in the Learning phase. Preserve recent, daily, weekly and irregular event offsets.
4. Define probability-aware aggregation and consistency. Full station memberships qualify for direct consistency. Partial-cohort loss and dependence assumptions require separate decisions.
5. Preserve departure provenance as unavailable. Scheduled dwell supports the conditional formulation additional_dwell = actual_dwell − scheduled_dwell, departure_delay = arrival_delay + additional_dwell, predicted_departure_delay = predicted_arrival_delay + predicted_additional_dwell, and ETD = ETA + scheduled_dwell + predicted_additional_dwell. Duplicated labels cannot identify nonzero physical dwell residuals.

Strict historical forecast eligibility remains zero. Describe future evaluation as retrospective under the approved candidate-time and availability assumptions. Run states and interactions are proxies.

[Final audit](./final_data_layer_validation.md) · [Model input contract](./model_input_contract.md) · [Approved architecture](../../ARCHITECTURE.md)
