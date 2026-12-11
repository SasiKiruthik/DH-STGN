"""Allowlisted graph encodings and training-only statistics."""

import numpy as np

from src.data_preparation.feature_normalization import Moments

from .dynamic_graph import (CONNECTED, INTERACTION, OBSERVED, PAIR_CONTINUOUS, REVERSE_OBSERVED,
                            REVERSE_SCHEDULED, RUN_CONTINUOUS, SCHEDULE_CONTINUOUS, SCHEDULED, STATION_EDGE_CONTINUOUS)


EDGE_FIELDS = {
    CONNECTED: (STATION_EDGE_CONTINUOUS, ("valid_topology_distance",), ()),
    OBSERVED: (("latest_arrival_delay_minutes", "observation_age_minutes"), ("route_position_valid",), ()),
    SCHEDULED: (SCHEDULE_CONTINUOUS, ("scheduled_overdue", "scheduled_time_valid"), ("station_step",)),
    INTERACTION: (PAIR_CONTINUOUS, ("source_overdue_at_shared_station", "destination_overdue_at_shared_station"), ()),
}
EDGE_FIELDS[REVERSE_OBSERVED] = EDGE_FIELDS[OBSERVED]
EDGE_FIELDS[REVERSE_SCHEDULED] = EDGE_FIELDS[SCHEDULED]


def fit_section(target, values, fields):
    for name in fields:
        if name not in target:
            target[name] = Moments()
        summary = target[name]
        summary.update(np.asarray(values[name], dtype=np.float64), summary.n)


def finish_fit(sections):
    return {group: {name: moments.parameters() for name, moments in section.items()} for group, section in sections.items()}


def edge_statistics_key(relation):
    if relation == REVERSE_OBSERVED:
        return OBSERVED[1]
    if relation == REVERSE_SCHEDULED:
        return SCHEDULED[1]
    return relation[1]


def encode(values, continuous, binary, categorical, parameters, size):
    names, columns, masks = [], [], {}
    for name in continuous:
        raw = np.asarray(values[name], dtype=np.float64)
        if np.isinf(raw).any():
            raise ValueError(f"Infinite canonical graph input {name}")
        missing = np.isnan(raw)
        params = parameters[name]
        columns += [np.where(missing, 0, (raw - params["mean"]) / params["scale"]), missing]
        names += [name, name + "__missing"]
        masks[name] = ~missing
    for name in binary:
        columns.append(np.asarray(values[name], dtype=np.bool_))
        names.append(name)
    features = np.column_stack(columns).astype(np.float32) if columns else np.empty((size, 0), dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite normalized graph feature")
    return {"x": features, "feature_names": names, "validity": masks,
            "categorical": {name: np.asarray(values[name], dtype=np.int32) for name in categorical}}


def encode_edges(edge, relation, parameters):
    continuous, binary, categorical = EDGE_FIELDS[relation]
    result = encode(edge.values, continuous, binary, categorical, parameters[edge_statistics_key(relation)], edge.index.shape[1])
    result["edge_index"] = edge.index
    result["edge_attr"] = result.pop("x")
    result["audit"] = edge.audit
    return result


def graph_schema(manifest):
    services = manifest["tables"]["train_features"]["feature_allowlist"]
    stable_service = [name for name in services["continuous"] if name.startswith(("historical_", "rolling_"))]
    station = manifest["tables"]["station_features"]["feature_allowlist"]
    temporal = manifest["tables"]["temporal_features"]["feature_allowlist"]
    edges = []
    for relation, (continuous, binary, categorical) in EDGE_FIELDS.items():
        edges.append({
            "relation": list(relation), "continuous_input_allowlist": list(continuous),
            "binary_input_allowlist": list(binary), "categorical_input_allowlist": list(categorical),
            "numeric_missing_indicators": [name + "__missing" for name in continuous],
            "statistics_key": edge_statistics_key(relation),
            "direction": ("released_undirected_both_orientations" if relation == CONNECTED else
                          "deterministic_degree_bounded_both_orientations" if relation == INTERACTION else
                          "reverse_message_passing" if relation in (REVERSE_OBSERVED, REVERSE_SCHEDULED)
                          else "candidate_run_to_station_message_passing"),
        })
    return {
        "nodes": {
            "train_node": {"run_continuous": list(RUN_CONTINUOUS), "frozen_service_continuous": stable_service,
                           "categorical": ["train_service_category", "current_station_category"],
                           "binary": ["route_position_valid", "is_origin", "is_destination", "present"],
                           "missing_indicators": [name + "__missing" for name in (*RUN_CONTINUOUS, *stable_service)]},
            "station_node": {"frozen_station_inputs": station, "frozen_calendar_inputs": temporal,
                             "missing_indicators": [name + "__missing" for group in (station, temporal)
                                                    for role in ("continuous", "bounded") for name in group.get(role, [])]},
        },
        "edges": edges,
        "audit_only": ["run_index", "source_row_number", "schedule_row_number", "source_date_key",
                       "latest_event_minute", "active_until", "scheduled_visit_id", "released_component_id",
                       "raw_released_distance", "scheduled_arrival_minute"],
        "target_only": ["target_available", "target_actual_time", "realized_lead_minutes", "reported_arrival_delay_label",
                        "reported_departure_delay_label", "severe_delay", "target_member_ids", "cohort_alignment", "target_counts"],
        "units": {"delay_and_durations": "minutes", "distances": "kilometres", "index": "zero-based except source row and station step"},
    }
