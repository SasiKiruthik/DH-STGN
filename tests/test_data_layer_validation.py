import numpy as np
import polars as pl
import pytest

from src.validation.graph_checks import RELATIONS, MomentsCheck, interactions, replay_states
from src.validation.model_checks import independent_batch
from src.validation.release import AuditFailure, BOUNDS, check, equal_frame, partition
from src.validation.target_checks import expected_station_index, query_population


def test_half_open_splits_and_complete_station_interval_population():
    boundaries = pl.DataFrame({"minute": [-1, 0, 10079, 10080, 33239, 33240, 36479, 36480, 43199, 43200]})
    assert boundaries.select(partition("minute")).to_series().to_list() == [
        None, "context", "context", "train", "train", "validation", "validation", "test", "test", None,
    ]
    index = expected_station_index()
    assert index.height == 1647
    for split in ("train", "validation", "test"):
        lo, hi = BOUNDS[split]
        rows = index.filter(pl.col("split") == split)
        assert rows["cutoff_hour"].min() * 60 == lo
        assert (1 + rows["target_hour"].max()) * 60 == hi
        assert (rows["target_hour"] - rows["cutoff_hour"] + 1).to_list() == rows["horizon_hours"].to_list()


def test_independent_expiration_and_reactivation_and_terminal_batch_order():
    events = pl.DataFrame({
        "candidate_run_id": ["run"]*6, "event_minute": [60, 500, 501, 620, 620, 900],
        "source_row_number": [1, 2, 3, 4, 5, 6], "schedule_row": [1, 3, 2, 4, 5, 6],
        "position": [1, 3, 2, 4, 5, 6], "station_code": ["A"]*6, "delay": [0, 5, 7, 1, 2, 8],
        "terminal": [False, False, False, True, False, False],
    })
    runs = pl.DataFrame({"candidate_run_id": ["run"], "run_index": [0]})
    updates, terminal = replay_states(events, runs, {"A": 0}, {i: 60 for i in range(1,7)}, end=1000)
    assert updates["state_start"].to_list() == [61, 501, 502]
    assert updates["active_until"].to_list() == [421, 502, 621]
    assert updates["run_delay_change_count"].to_list() == [0, 0, 1]
    assert updates["run_latest_delay_change_minutes"].to_list() == [None, None, 7]
    assert terminal.row(0) == (0, 4, 621)


def test_independent_interactions_inclusive_and_undirected_degree_bounded():
    visits = [(0, 1, 0), (1, 1, 29), (2, 2, 0), (3, 2, 30), (4, 3, 0), (5, 3, 31)]
    count, picked, degree = interactions(visits)
    assert (count, picked) == (2, {(0, 1): (29, 1), (2, 3): (30, 1)})
    count, picked, degree = interactions([(i, 1, 0) for i in range(21)])
    assert count == 210 and max(degree.values()) == 16
    assert all(a < b for a,b in picked)
    assert interactions([])[0] == 0


def test_reference_query_population_includes_each_available_step_only():
    updates = pl.DataFrame({"state_start": [10081, 10140, 10000], "active_until": [10140, 10201, 10081],
                            "matched_schedule_source_row": [1, 2, 3]})
    next_rows = pl.DataFrame({"matched_schedule_source_row": [1, 1, 1, 2]})
    assert query_population(updates, next_rows, "hourly_joint") == 2
    assert query_population(updates, next_rows, "event_driven") == 4


def test_moment_verifier_rejects_contamination_and_requires_unit_scale_for_constant():
    audit = MomentsCheck()
    audit.add("constant", [0.0, 0.0, np.nan])
    frozen = {"constant": {"training_nonnull_count": 2, "mean": 0.0, "scale": 1.0, "zero_variance": True}}
    audit.verify(frozen, "train")
    audit.add("constant", [400.0])
    with pytest.raises(AuditFailure, match="training population"):
        audit.verify(frozen, "train")


def test_reference_label_threshold():
    labels = np.asarray([59, 60, 61])
    assert (labels >= 60).astype(np.int8).tolist() == [0, 1, 1]


def test_equal_frame_keeps_unavailable_values_distinct_from_zero():
    a = pl.DataFrame({"delay": [0.0, None, 4.0]})
    equal_frame(a, a.clone(), "value semantics")
    with pytest.raises(AuditFailure, match="delay"):
        equal_frame(a, a.fill_null(0), "value semantics")


def test_independent_batch_offsets_each_node_type_and_rejects_invalid_local_edges():
    def graph(n_train, n_station):
        edges = {rel: {"edge_index": np.empty((2,0), dtype=np.int64),
                       "edge_attr": np.empty((0,1), dtype=np.float32)} for rel in RELATIONS}
        if n_train:
            edges[RELATIONS[1]] = {"edge_index": np.array([[0],[0]]), "edge_attr": np.ones((1,1))}
        return {"train_node": {"x": np.zeros((n_train,2))}, "station_node": {"x": np.zeros((n_station,3))}, "relations": edges}
    graphs = [graph(0, 2), graph(2, 3), graph(1, 4)]
    _, edges, offsets = independent_batch(graphs)
    assert offsets["train_node"].tolist() == [0,0,2,3]
    assert offsets["station_node"].tolist() == [0,2,5,9]
    assert edges[RELATIONS[1]]["edge_index"].tolist() == [[0,2],[2,5]]
    graphs[-1]["relations"][RELATIONS[1]]["edge_index"][1,0] = 4
    with pytest.raises(AuditFailure, match="different graph samples"):
        independent_batch(graphs)
