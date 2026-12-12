"""CPU and leakage tests for the frozen PyG input boundary."""

from copy import copy
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from torch_geometric.data import HeteroData

from scripts.validate_learning_environment import (
    GRAPH_DIRECTORY, HISTORY_CUTOFF, HISTORY_SPEC, ROOT, SAMPLED_CUTOFFS, memory_status,
    reconcile_graph, smoke_gradient, synthetic_snapshot,
)
from src.graph_construction.graph_loader import GraphLoader
from src.learning.data.batching import GraphSample, batch_samples
from src.learning.data.device_utils import cpu_profile, resolve_device
from src.learning.data.input_validation import EDGE_WIDTHS, NODE_WIDTHS, FrozenContract
from src.learning.data.supervision_adapter import ForecastQueries, SupervisionAdapter, TensorRows, masked_pairs
from src.learning.data.temporal_adapter import BRANCHES, TemporalAdapter
from src.learning.data.tensor_adapter import TensorAdapter


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(cpu_profile(ROOT)["torch_num_threads"])
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def synthetic():
    return TensorAdapter(FrozenContract.read(ROOT))


@pytest.fixture(scope="module")
def production():
    _, available = memory_status()
    assert available is None or available >= 2 * 1024**3, f"Need 2 GiB available RAM, found {available} bytes"
    loader = GraphLoader(GRAPH_DIRECTORY, ROOT)
    return loader, TensorAdapter.from_loader(loader), SupervisionAdapter(loader)


@pytest.fixture(scope="module")
def training(production):
    loader, adapter, supervision = production
    samples = []
    for t in (11580, 11640):
        inputs = adapter.convert(loader.get_graph_snapshot(t))
        queries = supervision.issue(inputs)
        samples.append(GraphSample(inputs, queries, supervision.retrieve(queries)))
    return samples


def assert_same_graph(before, after):
    assert before.graph.metadata() == after.graph.metadata()
    assert before.identity == after.identity
    for left, right in zip(before.graph.stores, after.graph.stores, strict=True):
        assert set(left) == set(right)
        for name, tensor in left.items():
            if torch.is_tensor(tensor):
                assert torch.equal(tensor, right[name]), name


def test_cpu_and_synthetic_heterodata(synthetic):
    torch.testing.assert_close(torch.tensor([[1., 2.]]) @ torch.tensor([[2.], [3.]]), torch.tensor([[8.]]))
    source = synthetic_snapshot(synthetic.contract)
    inputs = synthetic.convert(source)
    graph = inputs.graph
    assert isinstance(graph, HeteroData)
    assert graph.metadata() == (list(NODE_WIDTHS), list(EDGE_WIDTHS))
    reconcile_graph(synthetic, source, inputs)
    assert graph["train_node"].x.shape == (2, 96)
    assert graph["station_node"].x.shape == (3, 101)
    assert inputs.identity.train_services == ("00123", "00123")
    assert len(set(inputs.identity.identities["train_node"])) == 2
    scheduled = graph["train_node", "scheduled_to_visit", "station_node"]
    observed = graph["train_node", "latest_observed_at", "station_node"]
    assert scheduled.edge_index.tolist() == [[0, 0], [0, 0]]
    assert scheduled.scheduled_visit_id.tolist() == [101, 102]
    assert observed.num_edges == 1
    assert observed.edge_index[:, 0].tolist() == scheduled.edge_index[:, 0].tolist()
    smoke_gradient(graph)


def test_all_empty_node_types_and_relations(synthetic):
    source = synthetic_snapshot(synthetic.contract, train_ids=(), station_ids=())
    inputs = synthetic.convert(source)
    reconcile_graph(synthetic, source, inputs)
    for relation, width in EDGE_WIDTHS.items():
        assert inputs.graph[relation].edge_index.shape == (2, 0)
        assert inputs.graph[relation].edge_attr.shape == (0, width)


@pytest.mark.parametrize("corruption, message", [
    ("order", "order"), ("nan", "numerical matrix"), ("category", "category"),
    ("mask", "invalid mask"), ("endpoint", "endpoint out of range"), ("identity", "identity mapping"),
])
def test_input_validation_rejects_corrupt_blocks(synthetic, corruption, message):
    source = synthetic_snapshot(synthetic.contract)
    train = source["train_node"]
    edge = source["relations"]["train_node", "scheduled_to_visit", "station_node"]
    if corruption == "order":
        train["feature_names"] = train["feature_names"][::-1]
    elif corruption == "nan":
        train["x"][0, 0] = np.nan
    elif corruption == "category":
        train["categorical"]["train_service_category"][0] = -1
    elif corruption == "mask":
        next(iter(train["validity"].values()))[0] = False
    elif corruption == "endpoint":
        edge["edge_index"][1, 0] = len(source["station_node"]["global_index"])
    else:
        train["global_index"][1] = train["global_index"][0]
    with pytest.raises(ValueError, match=message):
        synthetic.convert(source)


def test_tensor_ownership_and_explicit_allowlist(synthetic):
    source = synthetic_snapshot(synthetic.contract)
    expected = synthetic.convert(source)
    forbidden = {"target_available": np.ones(2), "realized_lead_minutes": np.ones(2),
                 "candidate_reported_actual_arrival": np.ones(2), "realized_hierarchical_membership": np.ones(2)}
    source.update(forbidden)
    source["train_node"].update(forbidden)
    source["relations"]["train_node", "scheduled_to_visit", "station_node"]["audit"].update(forbidden)
    converted = synthetic.convert(source)
    assert_same_graph(expected, converted)
    converted.graph["train_node"].x[0, 0] = 100
    assert source["train_node"]["x"][0, 0] != 100


def test_type_specific_batch_offsets_and_empty_graph(synthetic):
    first = synthetic.convert(synthetic_snapshot(synthetic.contract))
    second = synthetic.convert(synthetic_snapshot(synthetic.contract, train_ids=(7,), station_ids=(1, 4)))
    empty = synthetic.convert(synthetic_snapshot(synthetic.contract, train_ids=(), station_ids=(4,)))
    for inputs in ((first,), (first, second), (empty, second)):
        batch = batch_samples(GraphSample(item) for item in inputs).graph
        for kind in NODE_WIDTHS:
            expected = torch.cat([item.graph[kind].global_index for item in inputs])
            assert torch.equal(batch[kind].global_index, expected)
        for relation in EDGE_WIDTHS:
            source, _, target = relation
            rows = batch[relation].edge_index
            assert torch.equal(batch[source].batch[rows[0]], batch[target].batch[rows[1]])
            for i, item in enumerate(inputs):
                subset = batch[source].batch[rows[0]] == i
                offset = torch.tensor([[batch[source].ptr[i]], [batch[target].ptr[i]]])
                assert torch.equal(rows[:, subset], item.graph[relation].edge_index + offset)
                assert torch.equal(batch[relation].edge_attr[subset], item.graph[relation].edge_attr)
                if "scheduled_visit_id" in item.graph[relation]:
                    assert torch.equal(batch[relation].scheduled_visit_id[subset], item.graph[relation].scheduled_visit_id)


@pytest.mark.parametrize("family,minute", [(family, t) for family, points in SAMPLED_CUTOFFS.items() for t in points])
def test_production_tensor_reconciliation(production, family, minute):
    loader, adapter, supervision = production
    source = loader.get_graph_snapshot(minute, family)
    inputs = adapter.convert(source)
    reconcile_graph(adapter, source, inputs)
    graph = inputs.graph
    assert tuple(graph["station_node"].x.shape) == (4735, 101)
    if minute == 0:
        assert graph["train_node"].num_nodes == 0
    if minute == 11580:
        assert graph["train_node"].num_nodes == 1341
        assert len(set(inputs.identity.train_services)) < graph["train_node"].num_nodes
    queries = supervision.issue(inputs)
    if family == "event_driven" or minute in (0, 33180, 43140):
        labels = supervision.retrieve(queries)
        if family == "event_driven":
            assert labels.station is None and labels.groups is None
        else:
            assert set(labels.station["horizon_hours"].tolist()) == ({1} if minute else set())


def test_train_and_station_supervision_reconcile(production, training):
    loader, _, _ = production
    inputs, queries, labels = vars(training[0]).values()
    q = queries.rows
    graph = inputs.graph
    assert torch.equal(graph["train_node"].global_index[q["run_local_index"]], q["run_index"])
    assert torch.equal(graph["station_node"].global_index[q["station_local_index"]], q["target_station_index"])
    source = loader.get_train_supervision(q["sample_id"].tolist())
    train = labels.train
    assert train["sample_id"].tolist() == source["sample_id"].to_list()
    assert train["arrival_mask"].tolist() == source["target_available"].to_list()
    assert train["departure_mask"].tolist() == source["valid_reported_departure_label"].fill_null(False).to_list()
    assert train["arrival_mask"].any() and (~train["arrival_mask"]).any()
    assert not train["independent_departure_provenance"].any()
    scheduled = graph["train_node", "scheduled_to_visit", "station_node"]
    expected_visits = zip(*scheduled.edge_index.tolist(), scheduled.scheduled_visit_id.tolist(),
                          scheduled.category_station_step.tolist(), strict=True)
    observed_visits = zip(q["run_local_index"].tolist(), q["station_local_index"].tolist(),
                          q["target_schedule_row"].tolist(), q["station_step"].tolist(), strict=True)
    assert set(observed_visits) == set(expected_visits)
    for value, mask in (("arrival_delay_minutes", "arrival_mask"), ("departure_delay_minutes", "departure_mask"),
                        ("severe_delay", "severe_mask")):
        valid = train[mask]
        assert torch.equal(train[value][valid], torch.tensor(source.filter(pl.Series(valid.tolist()))[value].to_list(),
                                                              dtype=train[value].dtype))
        assert not train[value][~valid].count_nonzero()
    assert set(train.tensors).isdisjoint({"actual_dwell_minutes", "realized_lead_minutes"})
    pred = torch.zeros_like(train["arrival_delay_minutes"], requires_grad=True)
    selected, truth = masked_pairs(pred, train["arrival_delay_minutes"], train["arrival_mask"])
    (selected - truth).abs().sum().backward()
    assert not pred.grad[~train["arrival_mask"]].count_nonzero()
    assert len(truth) == train["arrival_mask"].sum()
    station = labels.station
    views = loader.get_station_supervision(inputs.identity.cutoff_minute)
    for view, frame in views.items():
        positions = torch.tensor([name == view for name in station.metadata["view"]])
        assert station["station_index"][positions].tolist() == frame["station_index"].to_list()
        assert station["target_available"][positions].tolist() == frame["target_available"].to_list()
        assert station["eligible_observation_count"][positions].tolist() == frame["eligible_observation_count"].to_list()
        torch.testing.assert_close(station["target_mean_minutes"][positions],
                                   torch.tensor(frame["target_mean_minutes"].fill_null(0).to_list(), dtype=torch.float32))
    assert torch.equal(graph["station_node"].global_index[station["station_local_index"]], station["station_index"])


def test_supervision_order_and_hierarchy_require_exact_membership(production, training):
    _, _, adapter = production
    sample = training[0]
    q = sample.queries.rows
    selected_indices = [len(q) - 1, 0]
    subset = ForecastQueries(sample.queries.identity, TensorRows(
        {key: values[selected_indices] for key, values in q.tensors.items()},
        {key: tuple(values[i] for i in selected_indices) for key, values in q.metadata.items()}))
    targets = adapter.retrieve(subset, horizons=()).train
    assert torch.equal(targets["sample_id"], q["sample_id"][selected_indices])
    with pytest.raises(ValueError, match="corresponding station target"):
        adapter.retrieve(subset)
    labels = sample.supervision
    groups, members = labels.groups, labels.members
    assert groups["full_cohort_alignment"].any() and groups["partial_cohort_alignment"].any()
    assert not (groups["full_cohort_alignment"] & groups["partial_cohort_alignment"]).any()
    assert torch.equal(members["sample_id"], labels.train["sample_id"][members["train_target_index"]])
    assert torch.equal(torch.bincount(members["group_index"], minlength=len(groups)), groups["matched_query_count"])
    assert torch.equal(labels.station["eligible_observation_count"][groups["station_target_index"]],
                       groups["full_station_target_member_count"])


def test_real_batch_supervision_and_device_transfer(training):
    first, second = training
    batch = batch_samples(training).to("cpu")
    train, stations, groups, members = (batch.supervision.train, batch.supervision.station,
                                        batch.supervision.groups, batch.supervision.members)
    assert torch.equal(train["sample_id"], batch.queries["sample_id"][train["query_index"]])
    assert torch.equal(members["sample_id"], train["sample_id"][members["train_target_index"]])
    assert torch.equal(members["sample_index"], groups["sample_index"][members["group_index"]])
    assert torch.equal(groups["sample_index"], stations["sample_index"][groups["station_target_index"]])
    assert torch.equal(batch.queries["sample_index"], batch.graph["train_node"].batch[batch.queries["run_local_index"]])
    offset = first.inputs.graph["station_node"].num_nodes
    assert torch.equal(batch.queries["station_local_index"][len(first.queries.rows):],
                       second.queries.rows["station_local_index"] + offset)
    assert all(t.device.type == "cpu" for table in (batch.queries, train, stations, groups, members)
               for t in table.tensors.values())
    assert batch.identities[0] == first.inputs.identity
    assert first.to("cpu").inputs.graph is not first.inputs.graph
    smoke_gradient(first.inputs.graph, first)


def test_unavailable_cuda_and_import_side_effects(monkeypatch):
    def reject():
        raise AssertionError("CPU selection should not query CUDA")

    monkeypatch.setattr(torch.cuda, "is_available", reject)
    assert resolve_device("cpu") == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        resolve_device("cuda:0")
    assert torch.get_num_threads() == cpu_profile(ROOT)["torch_num_threads"]


def test_temporal_alignment_matches_released_history(production):
    loader, adapter, _ = production
    raw = loader.get_graph_history(HISTORY_CUTOFF, HISTORY_SPEC)
    temporal = TemporalAdapter(loader, adapter.contract).convert(HISTORY_CUTOFF, raw).to("cpu")
    assert len(temporal.train_run_index) > 0
    assert temporal.station_global_index.tolist() == loader.stations["station_index"].to_list()
    assert set(temporal.branches) == set(BRANCHES)
    for name, branch in temporal.branches.items():
        original = raw["branches"][name]
        assert branch.time_offsets.tolist() == original["relative_minutes"]
        assert torch.equal(branch.train_presence, torch.from_numpy(original["presence"]))
        assert not branch.train_history[~branch.train_presence].count_nonzero()
        for t, snap in enumerate(original["snapshots"]):
            for state, axis, kind in ((branch.train_history, temporal.train_run_index, "train_node"),
                                     (branch.station_history, temporal.station_global_index, "station_node")):
                idx = torch.searchsorted(axis, torch.tensor(snap[kind]["global_index"].tolist()))
                assert np.array_equal(state[t, idx].numpy(), snap[kind]["x"])
    assert temporal.branches["event"].time_offsets.tolist()[-1] == 0
    assert (~temporal.branches["recent"].train_presence).any()
    assert TemporalAdapter(loader, adapter.contract).get(22, {"event": 4}).branches["event"].time_offsets.tolist() == [
        -16, -13, -11, -1]


def test_temporal_reordering_disappearance_and_reactivation(synthetic):
    stations = pl.DataFrame({"station_index": [1, 4], "station_code": ["ST1", "ST4"]})
    temporal = TemporalAdapter(SimpleNamespace(stations=stations), synthetic.contract)
    points = [
        synthetic_snapshot(synthetic.contract, train_ids=(9, 7), station_ids=(4, 1), minute=11460),
        synthetic_snapshot(synthetic.contract, train_ids=(9, 11), station_ids=(1, 4), minute=11520),
        synthetic_snapshot(synthetic.contract, train_ids=(7, 11), station_ids=(4, 1), minute=11580),
    ]
    presence = [[True, True, False], [False, True, True], [True, False, True]]
    branches = {name: {"snapshots": [], "relative_minutes": [], "presence": np.empty((0, 3), dtype=np.bool_)}
                for name in BRANCHES}
    branches["recent"] = {"snapshots": points, "relative_minutes": [-120, -60, 0], "presence": np.asarray(presence)}
    raw = {"train_run_index": np.array([7, 9, 11], dtype=np.uint32), "branches": branches}
    aligned = temporal.convert(11580, raw)
    b = aligned.branches["recent"]
    assert b.train_presence.tolist() == presence
    assert np.array_equal(b.station_history[0, 0].numpy(), points[0]["station_node"]["x"][1])
    assert np.array_equal(b.train_history[0, 0].numpy(), points[0]["train_node"]["x"][1])
    assert not b.train_history[1, 0].count_nonzero()
    assert aligned.branches["weekly"].train_history.shape == (0, 3, 96)
    with pytest.raises(ValueError, match="invalid historical time offsets"):
        temporal.convert(11579, raw)


def test_mixed_split_supervision_rejected(production, training):
    loader, adapter, _ = production
    other = adapter.convert(loader.get_graph_snapshot(33240))
    with pytest.raises(ValueError, match="Cannot mix chronological splits"):
        batch_samples([training[0], GraphSample(other)])


def test_graph_and_history_without_supervision_or_normalization_fit(monkeypatch, production, training):
    from src.data_preparation import feature_normalization
    from src.graph_construction import graph_normalization

    def guard(operation):
        def call(path, *args, **kwargs):
            name = str(path).replace("\\", "/").lower()
            assert "/supervision/" not in name and not any(word in name.split("/")[-1]
                                                            for word in ("target", "membership", "hierarchical")), name
            return operation(path, *args, **kwargs)
        return call

    def fail(*args, **kwargs):
        raise AssertionError("The input adapter must not refit normalization")

    monkeypatch.setattr(pl, "scan_parquet", guard(pl.scan_parquet))
    monkeypatch.setattr(pl, "read_parquet", guard(pl.read_parquet))
    monkeypatch.setattr(feature_normalization.FeatureFit, "update", fail)
    monkeypatch.setattr(feature_normalization.FeatureFit, "parameters", fail)
    monkeypatch.setattr(graph_normalization, "fit_section", fail)
    monkeypatch.setattr(graph_normalization, "finish_fit", fail)
    loader, adapter, _ = production
    assert_same_graph(training[0].inputs, adapter.convert(loader.get_graph_snapshot(11580)))
    history = TemporalAdapter(loader, adapter.contract).get(11580, {"recent": 2, "event": 1})
    assert history.branches["recent"].time_offsets.tolist() == [-60, 0]


def test_future_observation_and_membership_perturbation(monkeypatch, production, training):
    loader, adapter, labels = production
    cutoff = training[0].inputs.identity.cutoff_minute
    future = loader.index.updates["event_minute"] >= cutoff
    altered = copy(loader.index)
    altered.updates = dict(loader.index.updates)
    assert int(future.sum()) > 128
    for field, delta in (("event_minute", 127), ("latest_arrival_delay_minutes", 39)):
        values = altered.updates[field].copy()
        values[future] += delta
        altered.updates[field] = values
    before = TemporalAdapter(loader, adapter.contract).get(cutoff, {"recent": 2, "event": 1})
    source = loader._supervision("hierarchical_matches").filter(pl.col("cutoff_hour") * 60 > cutoff).limit(128).collect()
    changed = source.with_columns(pl.col("source_row_number") + 2000000, pl.col("arrival_delay_minutes") + 987)
    assert source.height == 128 and not source.equals(changed)
    following = loader.get_train_forecast_queries(cutoff + 60, "hourly_joint")["sample_id"].head(128)
    future_labels = loader.get_train_supervision(following)
    changed_labels = future_labels.with_columns(pl.col("arrival_delay_minutes") + 987)
    assert future_labels.height == 128 and not future_labels.equals(changed_labels)
    scan = pl.scan_parquet
    attempted = []

    def inject(path, *args, **kwargs):
        if "hierarchical_matches" in str(path):
            attempted.append(path)
            return changed.lazy()
        if "hourly_joint_train_supervision" in str(path):
            attempted.append(path)
            return changed_labels.lazy()
        return scan(path, *args, **kwargs)

    monkeypatch.setattr(loader, "index", altered)
    monkeypatch.setattr(pl, "scan_parquet", inject)
    inputs = adapter.convert(loader.get_graph_snapshot(cutoff))
    assert_same_graph(training[0].inputs, inputs)
    query = labels.issue(inputs).rows
    expected = training[0].queries.rows
    assert query.metadata == expected.metadata and all(torch.equal(t, expected[name]) for name, t in query.tensors.items())
    after = TemporalAdapter(loader, adapter.contract).get(cutoff, {"recent": 2, "event": 1})
    for name in BRANCHES:
        for field, values in vars(before.branches[name]).items():
            assert torch.equal(values, getattr(after.branches[name], field))
    assert not attempted
