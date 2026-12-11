import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from src.data_preparation.chronological_splitting import Grid
from src.graph_construction.expiration_diagnostic import expiration_limits, exposures, hourly_repetitions
from src.graph_construction.dynamic_graph import Edges, INTERACTION, RELATIONS, RUN_CONTINUOUS, edge_index, potential_interactions
from src.graph_construction.forecast_sampling import forecast_queries, join_labels
from src.graph_construction.graph_loader import GraphLoader, grid_from_manifest
from src.graph_construction.graph_build import replay_hourly
from src.graph_construction.graph_normalization import EDGE_FIELDS, encode
from src.graph_construction.graph_validation import feature_path, verify_graph_inputs
from src.graph_construction.hierarchical_alignment import alignment
from src.graph_construction.static_graph import route_templates, service_index, station_connectivity
from src.graph_construction.train_run_state import schedule_lookups, state_intervals


ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/graph_construction.yaml").read_text(encoding="utf-8"))


def sample_routes():
    return pl.DataFrame({
        "schedule_row_number": [11, 12, 13, 14], "train_number": ["00961"] * 4,
        "station_code": ["NAN", "BB", "NAN", "CC"], "route_position": [1, 2, 3, 4],
        "candidate_arrival_offset_minutes": [60, 120, 180, 240],
        "route_position_valid": [True] * 4, "is_destination": [False, False, False, True],
    })


def sample_events():
    return pl.DataFrame({
        "candidate_run_id": ["00961/d1", "00961/d1", "00961/d2", "00961/d1", "00961/d1", "00961/d2"],
        "source_row_number": [5, 7, 12, 8, 9, 13], "train_number": ["00961"] * 6,
        "matched_schedule_source_row": [11, 12, 11, 13, 14, 12],
        "route_position": [1, 2, 1, 3, 4, 2], "delay": [0, 5, 0, 5, 0, 5],
        "event_minute": [60, 125, 60, 185, 185, 305],
    })


def select_at(states, cutoff):
    return (states.filter((pl.col("state_start") <= cutoff) & (pl.col("state_end") > cutoff))
            .select("candidate_run_id", "source_row_number", "event_minute").sort("candidate_run_id"))


def test_half_open_run_updates_and_terminal_precedence_in_a_batch():
    states, evidence = state_intervals(sample_events(), sample_routes(), 400)
    assert select_at(states, 60).is_empty()
    assert select_at(states, 61)["source_row_number"].to_list() == [5, 12]
    assert select_at(states, 125)["source_row_number"].to_list() == [5, 12]
    assert select_at(states, 126)["source_row_number"].to_list() == [7, 12]
    assert select_at(states, 185)["source_row_number"].to_list() == [7, 12]
    assert select_at(states, 186)["source_row_number"].to_list() == [12]
    assert evidence.filter(pl.col("is_destination"))["_terminal_minute"].item() == 185


def test_future_terminal_and_future_delay_changes_leave_earlier_state_unchanged():
    source = sample_events()
    future_changed = source.with_columns(
        pl.when(pl.col("event_minute") >= 185).then(pl.col("event_minute") + 60).otherwise(pl.col("event_minute"))
        .alias("event_minute")
    )
    original, _ = state_intervals(source, sample_routes(), 500)
    changed, _ = state_intervals(future_changed, sample_routes(), 500)
    for cutoff in (60, 61, 125, 126, 185):
        assert select_at(original, cutoff).equals(select_at(changed, cutoff))
    pop = lambda states: states.filter((pl.col("state_start") <= 126) & (pl.col("state_end") > 126))
    keys = ["candidate_run_id", "station_step", "target_schedule_row", "target_scheduled_minute"]
    assert schedule_lookups(pop(original), sample_routes(), [1, 2, 3]).select(keys).equals(
        schedule_lookups(pop(changed), sample_routes(), [1, 2, 3]).select(keys))


def test_upcoming_occurrence_keys_preserve_repeated_station_and_overdue_schedule():
    states, _ = state_intervals(sample_events(), sample_routes(), 400)
    first = states.filter((pl.col("candidate_run_id") == "00961/d1") & (pl.col("route_position") == 1))
    result = schedule_lookups(first, sample_routes(), [1, 2, 3])
    assert result["target_schedule_row"].to_list() == [12, 13, 14]
    assert result["target_station_code"].to_list() == ["BB", "NAN", "CC"]
    assert result["target_scheduled_minute"][0] - 124 == -4


def test_expiration_age_inclusive_and_schedule_grace_is_bounded():
    caps = expiration_limits(np.array([100, 100, 100]), np.array([np.nan, 1000, 600]), CONFIG["expiration_diagnostic"])
    assert caps["age_120m"].tolist() == [221, 221, 221]
    assert caps["next_schedule_with_bounded_grace"].tolist() == [221, 821, 661]
    pop = exposures(np.array([101, 221]), np.array([221, 222]), 219, 223)
    assert pop.tolist() == [1, 1, 1, 0]
    assert hourly_repetitions(np.array([60, 61, 60]), np.array([61, 120, 121])).tolist() == [1, 0, 2]


def test_static_release_and_graph_input_integrity():
    feature_dir, manifest, fit, snapshot = verify_graph_inputs(ROOT, CONFIG)
    feature = lambda name: pl.read_parquet(feature_path(feature_dir, manifest, name))
    stations, edges, sizes = station_connectivity(feature("spatial_features"), feature("topology_features"))
    assert (stations.height, edges.height, sizes) == (4735, 18672, [4727, 6, 2])
    assert "NAN" in stations["station_code"] and "TMA" not in stations["station_code"]
    assert edges["source_row_number"].n_unique() == 9336
    assert edges.filter(~pl.col("valid_topology_distance")).height == 10
    assert edges.filter(~pl.col("valid_topology_distance"))["usable_distance_km"].null_count() == 10
    assert edges["source_index"].max() < stations.height and edges["destination_index"].max() < stations.height
    task2 = ROOT / "data/interim/rstgcn_v1"
    schedules = pl.read_parquet(task2 / "train_schedules.parquet")
    observations = pl.read_parquet(task2 / "train_observations.parquet", columns=["train_number", "station_code"])
    service = service_index(observations, schedules, fit["tables"]["train_features"]["categories"]["train_number"])
    routes = route_templates(schedules, feature("route_features"), service, stations)
    assert observations.filter(pl.col("station_code") == "TMA").height == 30
    assert service.height == 3892 and service["train_number"].str.starts_with("0").sum() == 745
    assert routes.height == 85055 and routes["schedule_row_number"].n_unique() == 85055
    assert snapshot["available_actual_station_horizon_targets"] == 1540923
    assert Grid.from_config(CONFIG).hours == 720


def interaction(source, station, minute, n, cap=16):
    scheduled = Edges(edge_index(np.array(source), np.array(station)), {},
                      {"scheduled_arrival_minute": np.array(minute), "cutoff_minute": 55})
    return potential_interactions(scheduled, np.arange(n), np.arange(n) * 2, cap=cap)


def test_interaction_29_30_31_inclusive_and_bidirectional():
    edges, stats = interaction([0, 1, 2, 3, 4, 5], [1, 1, 2, 2, 3, 3], [20, 49, 20, 50, 20, 51], 6)
    assert edges.index.tolist() == [[0, 2, 1, 3], [1, 3, 0, 2]]
    assert stats["candidate_pairs"] == stats["retained_pairs"] == 2
    assert edges.values["minimum_scheduled_gap_minutes"].tolist() == [29, 30, 29, 30]
    assert edges.values["arrival_delay_difference_minutes"].tolist() == [-2, -2, 2, 2]


def test_interaction_degree_cap_survives_symmetrization_and_repeated_stations():
    n = 20
    source, station, minutes = list(range(n)) + [0, 1, 0, 1], [0] * n + [0, 0, 1, 1], [60] * (n + 4)
    edges, stats = interaction(source, station, minutes, n)
    assert stats["candidate_pairs"] == n * (n - 1) // 2
    assert max(stats["degrees"]) == 16
    assert not np.any(edges.index[0] == edges.index[1])
    repeated = (edges.index[0] == 0) & (edges.index[1] == 1)
    assert edges.values["shared_station_count"][repeated].item() == 2
    assert edges.index.shape[1] == 2 * stats["retained_pairs"]
    repeated_run, _ = interaction(source[::-1], station[::-1], minutes[::-1], n)
    np.testing.assert_array_equal(edges.index, repeated_run.index)


def test_empty_interaction_and_numeric_mask_preserve_zero():
    empty, stats = interaction([], [], [], 0)
    assert empty.index.shape == (2, 0) and stats["retained_pairs"] == 0
    result = encode({"delay": [0.0, None]}, ["delay"], [], [], {"delay": {"mean": 3.0, "scale": 1}}, 2)
    assert result["x"].tolist() == [[-3.0, 0.0], [0.0, 1.0]]
    assert result["validity"]["delay"].tolist() == [True, False]


def test_query_occurrence_and_label_join_keep_missing_and_overdue():
    grid = Grid.from_config(CONFIG)
    t = grid.ends[0] + 60
    routes = pl.DataFrame({
        "schedule_row_number": [11, 12, 13], "next_1_schedule_row": [12, 13, None],
        "next_2_schedule_row": [13, None, None], "next_3_schedule_row": pl.Series([None] * 3, dtype=pl.Int64),
        "station_index": [0, 1, 0], "station_code": ["NAN", "BB", "NAN"],
        "candidate_arrival_offset_minutes": [0, 20, 60], "scheduled_dwell_minutes": [0, 2, 3],
    })
    updates = pl.DataFrame({"update_index": [0], "run_index": [0], "service_index": [0], "source_row_number": [7],
                            "matched_schedule_source_row": [11], "origin_minute": [t - 30], "state_start": [t],
                            "active_until": [t + 60]})
    runs = pl.DataFrame({"run_index": [0], "train_number": ["00961"], "candidate_run_id": ["r"]})
    hour = forecast_queries(updates, routes, runs, grid, "hourly_joint")
    event = forecast_queries(updates, routes, runs, grid, "event_driven").collect()
    queries = hour.collect()
    assert queries["target_schedule_row"].to_list() == [12, 13]
    assert queries["scheduled_lead_minutes"].to_list() == [-10, 30]
    assert set(event["sample_id"]).isdisjoint(queries["sample_id"])
    target = pl.DataFrame({"target_candidate_eligible": [True], "candidate_run_id": ["r"], "matched_schedule_source_row": [13],
                          "split": ["train"], "source_row_number": [9], "source_row_id": ["row9"],
                          "arrival_delay_minutes": [60], "departure_delay_minutes": [60],
                          "valid_reported_departure_label": [True], "independent_departure_provenance": [False], "severe_delay": [1],
                          "candidate_reported_actual_arrival": [grid.origin + timedelta(minutes=t + 15)],
                          "candidate_actual_hour": [t // 60], "candidate_scheduled_hour": [t // 60]})
    past = pl.DataFrame({"candidate_run_id": ["r"], "matched_schedule_source_row": [11], "event_minute": [t - 1]})
    labels = join_labels(hour, target.lazy(), past, grid).collect()
    assert labels["target_available"].to_list() == [False, True]
    assert labels["departure_delay_minutes"].to_list() == [None, 60]
    changed = target.with_columns(pl.lit(grid.origin + timedelta(minutes=t)).alias("candidate_reported_actual_arrival"))
    unavailable = join_labels(hour, changed.lazy(), past, grid).collect()
    assert unavailable["supervision_outcome"].to_list() == ["no_eligible_exact_visit", "target_at_or_before_issue"]
    assert hour.collect().equals(queries)


def test_hierarchy_full_partial_exact_visit_and_interval_match():
    queries = pl.DataFrame({"family": ["hourly_joint"] * 3, "sample_id": [1, 2, 3], "split": ["train"] * 3,
                            "target_station_code": ["A", "B", "B"], "cutoff_minute": [600, 600, 660]})
    labels = pl.DataFrame({"target_available": [True] * 3, "sample_id": [1, 2, 3],
                           "source_row_number": [1, 2, 3], "arrival_delay_minutes": [20, 30, 40]})
    members = pl.DataFrame({"view": ["actual"] * 3, "split": ["train"] * 3, "station_code": ["A", "B", "B"],
                            "target_hour": [10, 10, 10], "source_row_number": [1, 2, 3]})
    intervals = pl.DataFrame({"split": ["train"], "cutoff_hour": pl.Series([10], dtype=pl.Int16), "horizon_hours": [1],
                              "target_hour": [10], "prediction_cutoff": [600], "target_interval_start": [600], "target_interval_end": [660]})
    targets = pl.DataFrame({"view": ["actual"] * 2, "split": ["train"] * 2, "station_code": ["A", "B"],
                            "target_hour": [10] * 2, "eligible_observation_count": [1, 2],
                            "target_delay_sum_minutes": [20, 70], "target_mean_minutes": [20., 35.]})
    result, match = alignment(*(f.lazy() for f in (queries, labels, intervals, members, targets)))
    result = result.collect()
    assert match.collect()["sample_id"].to_list() == [1, 2]
    assert result["full_cohort_alignment"].to_list() == [True, False]
    assert result["partial_cohort_alignment"].to_list() == [False, True]
    assert result["coverage_ratio"].to_list() == [1.0, 0.5]
    assert result["matched_subset_mean_minutes"].to_list() == [20.0, 30.0]
    assert result["target_mean_minutes"].to_list() == [20.0, 35.0]


def test_temporal_branches_are_separate_and_do_not_backfill_presence():
    loader = GraphLoader.__new__(GraphLoader)
    loader.grid = Grid.from_config(CONFIG)
    loader.event_cutoffs = np.array([1, 10140, 10141, 10202])
    loader.get_graph_snapshot = lambda minute, mode="hourly_joint": {
        "cutoff_minute": minute, "train_node": {"global_index": np.array([1, 2] if minute >= 10140 else [1])},
    }
    h = loader.get_graph_history(10141, {"recent": 2, "daily": 1, "weekly": 1, "event": 2})
    assert h["branches"]["recent"]["relative_minutes"] == [-61, -1]
    assert h["branches"]["daily"]["relative_minutes"] == [-1441]
    assert h["branches"]["weekly"]["relative_minutes"] == [-10081]
    assert h["branches"]["event"]["relative_minutes"] == [-1, 0]
    assert h["branches"]["recent"]["presence"].tolist() == [[True, False], [True, True]]


def test_manifest_grid_reconstructs_chronology_after_sorted_json_roundtrip():
    roundtrip = json.loads(json.dumps(CONFIG, sort_keys=True))
    assert grid_from_manifest(roundtrip) == Grid.from_config(CONFIG)


def test_graph_fit_ignores_validation_and_test_perturbations():
    class SmallGrid:
        ends = (60, 120, 180, 240)

        @staticmethod
        def cutoff_index():
            return pl.DataFrame({"cutoff_hour": [0, 1, 2, 3], "split": ["context", "train", "validation", "test"]})

        @staticmethod
        def timestamp(expr):
            return pl.col(expr)

    class Replay:
        def __init__(self, changed):
            self.changed = changed

        def view(self, cutoff):
            value = self.changed if cutoff >= 120 else 25.
            fields = {name: np.array([value]) for name in RUN_CONTINUOUS}
            fields.update(run_index=np.array([0]), event_minute=np.array([cutoff - 1]), active_until=np.array([cutoff + 1]))
            edges = {
                relation: Edges(np.array([[0], [0]]) if relation != INTERACTION else np.empty((2, 0), dtype=np.int64),
                                {name: np.array([value]) if relation != INTERACTION else np.empty(0)
                                 for group in EDGE_FIELDS[relation] for name in group}, {})
                for relation in RELATIONS
            }
            return fields, edges, {"candidate_pairs": 0, "retained_pairs": 0, "degrees": np.array([0])}

    updates = pl.DataFrame({"state_start": [60, 120], "active_until": [120, 180]} | {name: [25., 999.] for name in RUN_CONTINUOUS})
    topology = pl.DataFrame({"source_row_number": [1], "usable_distance_km": [10], "ntrains": [5]})
    _, baseline, _ = replay_hourly(Replay(5), updates, topology, SmallGrid(), CONFIG)
    changed = updates.with_columns(pl.when(pl.col("state_start") >= 120).then(1000.).otherwise(pl.col(name)).alias(name)
                                   for name in RUN_CONTINUOUS)
    _, later, _ = replay_hourly(Replay(1000), changed, topology, SmallGrid(), CONFIG)
    assert baseline == later
    assert later["train_node"]["latest_arrival_delay_minutes"]["mean"] == 25
