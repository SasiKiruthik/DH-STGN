"""Issued occurrence alignment, unified dwell and integrated forecast contracts."""

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest
import torch
import yaml

from scripts.validate_learning_environment import ROOT, synthetic_snapshot
from src.learning.data.batching import GraphBatch, GraphSample, batch_samples
from src.learning.data.forecast_inputs import IssuedForecasts, batch_issued_forecasts
from src.learning.data.input_validation import NODE_WIDTHS, FrozenContract
from src.learning.data.supervision_adapter import Supervision, TensorRows
from src.learning.data.tensor_adapter import TensorAdapter
from src.learning.models.dhstgn import DHSTGN
from src.learning.models.prediction_heads import PredictionHeads
from src.learning.models.query_representation import SCHEDULED, QueryRepresentation, scheduled_edge_rows
from src.learning.models.temporal_history import HistoryPreparer
from src.learning.models.unified_dwell import ScheduledTiming, conditional_dwell_distribution, unified_dwell


@pytest.fixture(scope="module", autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1212)
        yield


@pytest.fixture(scope="module")
def contract():
    return FrozenContract.read(ROOT)


@pytest.fixture(scope="module")
def design():
    return yaml.safe_load((ROOT / "configs/model_design.yaml").read_text(encoding="utf-8"))


def schedule(arrival, departure, dwell, *, terminal=None, arrival_anchor=None, departure_anchor=None):
    n = len(arrival)
    flags = lambda values, default: torch.tensor([default] * n if values is None else values, dtype=torch.bool)
    return ScheduledTiming(*(torch.tensor(rows, dtype=torch.float32) for rows in (arrival, departure, dwell)),
                           flags(arrival_anchor, True), flags(departure_anchor, True),
                           flags(terminal, False), flags(None, True))


def fixture(contract, *, minute=120, event=False, empty=False):
    snapshot = synthetic_snapshot(contract, minute=minute, train_ids=() if empty else (7, 9))
    snapshot["mode"] = "event_driven" if event else "hourly_joint"
    graph = TensorAdapter(contract).convert(snapshot)
    rel = graph.graph[SCHEDULED]
    rel.edge_attr[:, contract.edges[SCHEDULED].columns.index("scheduled_time_valid")] = 1
    n = 0 if empty else 2
    train = TensorRows({
        "sample_id": torch.tensor([minute * 10 + 2, minute * 10 + 1][:n], dtype=torch.int64),
        "run_index": torch.full((n,), 7, dtype=torch.int64),
        "service_index": torch.zeros(n, dtype=torch.int64),
        "target_schedule_row": rel.scheduled_visit_id.flip(0),
        "target_station_index": torch.ones(n, dtype=torch.int64),
        "station_step": torch.tensor([2, 1][:n], dtype=torch.int64),
        "cutoff_minute": torch.full((n,), minute, dtype=torch.int64),
        "run_local_index": torch.zeros(n, dtype=torch.int64),
        "station_local_index": torch.zeros(n, dtype=torch.int64),
        "sample_index": torch.zeros(n, dtype=torch.int64),
    }, {"target_station_code": ("ST1",) * n, "train_number": ("00123",) * n})
    hours = [] if event or empty else [1, 2, 3]
    station = TensorRows({
        "station_index": torch.tensor([1] * len(hours), dtype=torch.int64),
        "station_local_index": torch.zeros(len(hours), dtype=torch.int64),
        "horizon_hours": torch.tensor(hours, dtype=torch.int64),
        "target_hour": torch.tensor([minute // 60 + h - 1 for h in hours], dtype=torch.int64),
        "cutoff_minute": torch.full((len(hours),), minute, dtype=torch.int64),
        "sample_index": torch.zeros(len(hours), dtype=torch.int64),
    }, {"station_code": ("ST1",) * len(hours),
        "target_interval_start": tuple(graph.identity.cutoff + timedelta(hours=h - 1) for h in hours),
        "target_interval_end": tuple(graph.identity.cutoff + timedelta(hours=h) for h in hours)})
    timing = schedule([5, 3][:n], [9, 3][:n], [4, 0][:n], terminal=[False, True][:n])
    return graph, IssuedForecasts((graph.identity,), train, station, timing)


def features(inputs):
    return {kind: torch.randn(inputs.graph[kind].num_nodes, 128) for kind in NODE_WIDTHS}


def test_exact_query_dimensions_parallel_rows_and_accepted_mlp(contract, design):
    inputs, issued = fixture(contract)
    queries = QueryRepresentation(design).eval()
    seen = []
    hooks = [mlp[0].register_forward_pre_hook(lambda _, args: seen.append(args[0]))
             for mlp in (queries.train_mlp, queries.station_mlp)]
    fused = features(inputs)
    output = queries(fused, inputs, issued)
    for hook in hooks:
        hook.remove()
    assert output.scheduled_edge_rows.tolist() == [1, 0]
    assert issued.train["target_schedule_row"].tolist() == [102, 101]
    assert output.train.shape == (2, 128) and output.station.shape == (3, 128)
    assert [x.shape[-1] for x in seen] == [276, 136]
    assert queries.step.weight.shape == queries.horizon.weight.shape == (3, 8)
    assert queries.step.weight is not queries.horizon.weight
    assert torch.equal(seen[0][:, :128], fused["train_node"][[0, 0]])
    assert torch.equal(seen[0][:, 128:256], fused["station_node"][[0, 0]])
    assert torch.equal(seen[0][:, 256:264], queries.step.weight[[1, 0]])
    assert torch.equal(seen[0][:, -12:], inputs.graph[SCHEDULED].edge_attr[[1, 0]])
    assert torch.equal(seen[1][:, -8:], queries.horizon.weight)
    assert all(isinstance(q[1], torch.nn.GELU) and isinstance(q[2], torch.nn.Dropout) and len(q) == 4
               for q in (queries.train_mlp, queries.station_mlp))
    assert issued.station.metadata["target_interval_start"] == tuple(inputs.identity.cutoff + timedelta(hours=h)
                                                                    for h in range(3))


def test_missing_ambiguous_or_duplicate_occurrences_and_wrong_step(contract, design):
    inputs, issued = fixture(contract)
    train = issued.train
    with pytest.raises(ValueError, match="Missing or ambiguous"):
        scheduled_edge_rows(inputs.graph, replace(train, tensors=train.tensors | {
            "target_schedule_row": torch.tensor([500, 101]),
        }))
    with pytest.raises(ValueError, match="Missing or ambiguous"):
        scheduled_edge_rows(inputs.graph, replace(train, tensors=train.tensors | {"station_step": torch.tensor([1, 2])}))
    with pytest.raises(ValueError, match="Duplicate issued"):
        scheduled_edge_rows(inputs.graph, replace(train, tensors={k: value[:1].repeat(2) for k, value in train.tensors.items()}))
    block = inputs.graph[SCHEDULED]
    block.edge_index = block.edge_index[:, [0, 1, 1]]
    block.scheduled_visit_id = block.scheduled_visit_id[[0, 1, 1]]
    block.category_station_step = block.category_station_step[[0, 1, 1]]
    with pytest.raises(ValueError, match="Missing or ambiguous"):
        scheduled_edge_rows(inputs.graph, train)
    other, different = fixture(contract, minute=180)
    with pytest.raises(ValueError, match="query identity"):
        QueryRepresentation(design)(features(other), other, issued)


@pytest.mark.parametrize("event,empty", [(True, False), (False, True), (True, True)])
def test_event_queries_and_empty_families(contract, design, event, empty):
    inputs, issued = fixture(contract, minute=121 if event else 120, event=event, empty=empty)
    result = QueryRepresentation(design)(features(inputs), inputs, issued)
    assert result.train.shape == (0 if empty else 2, 128)
    assert result.station.shape == (0, 128)
    if event and not empty:
        _, hourly = fixture(contract)
        illegal = replace(issued, station=replace(hourly.station, tensors=hourly.station.tensors | {
            "cutoff_minute": torch.full((3,), 121),
        }))
        with pytest.raises(ValueError, match="hourly"):
            QueryRepresentation(design)(features(inputs), inputs, illegal)


def test_unified_dwell_signed_midnight_multiday_and_timing_masks():
    timing = schedule([1438, 1438, 2885, 3, 8, 2, 5], [1443, 1443, 2885, 8, 8, 8, 4],
                      [5, 5, 0, 5, 0, float("nan"), 1], terminal=[False, False, False, False, True, False, False])
    arrival_delay = torch.tensor([20., 20., 0., 1., 8., 0., 0.], requires_grad=True)
    actual = torch.tensor([8., 2., 0., 0., 0., 5., 2.])
    physical = unified_dwell(timing, arrival_delay, actual_dwell=actual)
    assert physical.additional_dwell.tolist() == [3., -3., 0., -5., 0., 0., 0.]
    assert physical.departure_delay.tolist() == [23., 17., 0., -4., 8., 0., 0.]
    assert physical.candidate_etd.tolist() == [1466., 1460., 2885., 4., 0., 0., 0.]
    assert torch.equal(physical.candidate_etd[physical.etd_valid],
                       (timing.departure + physical.departure_delay)[physical.etd_valid])
    assert physical.eta_valid.all() and physical.candidate_eta[4] == 16
    assert physical.etd_valid.tolist() == [True, True, True, True, False, False, False]
    fixed = unified_dwell(timing, arrival_delay)
    assert fixed.departure_delay is arrival_delay and not fixed.additional_dwell.requires_grad
    fixed.departure_delay.sum().backward()
    assert torch.equal(arrival_delay.grad, torch.ones_like(arrival_delay))
    invalid = schedule([5], [6], [1], arrival_anchor=[False])
    assert not unified_dwell(invalid, torch.ones(1)).eta_valid.any()


def test_future_conditional_parameters_and_paired_signed_arithmetic():
    raw = torch.tensor([[0., 0., 0., 2.], [0., 0., 0., 2.]])
    delays = torch.tensor([-60., 60.])
    dwell = conditional_dwell_distribution(raw, delays)
    torch.testing.assert_close(dwell.mu, 1.5 + torch.tensor(2.).tanh() * delays.div(60).tanh())
    torch.testing.assert_close(dwell.sigma, torch.full((2,), .675))
    paired = dwell.latent_quantile(torch.tensor([.4, .9])).float()
    result = unified_dwell(schedule([20., 20.], [25., 25.], [5., 5.]), delays, actual_dwell=paired)
    torch.testing.assert_close(result.departure_delay, delays + paired - 5)
    assert result.departure_delay[0] < 0 and paired[0] == 0


def test_severe_head_and_departure_mode(contract, design):
    _, issued = fixture(contract)
    model = PredictionHeads(design)
    train = torch.randn(2, 128, requires_grad=True)
    station = torch.randn(3, 128)
    out = model(train, station, issued.timing)
    assert out.departure.distribution is out.arrival and not list(model.departure.parameters())
    assert out.departure.reported_departure_label_available is None
    assert not (out.departure.independent_departure_provenance | out.departure.independent_dwell_valid).any()
    assert torch.equal(out.severe.logit, model.severe(train).squeeze(1))
    assert torch.equal(out.severe.probability, out.severe.logit.sigmoid())
    z = (torch.tensor(59.5, dtype=torch.float64).log() - out.arrival.mu.double()) / out.arrival.sigma.double()
    torch.testing.assert_close(out.severe.arrival_probability, (1 - out.arrival.p) * torch.special.ndtr(-z),
                               rtol=1e-10, atol=1e-12)
    assert model.severe_threshold == 59.5 and design["heads"]["severe_delay"]["threshold_reported_minutes_inclusive"] == 60
    for prob in (out.severe.probability, out.severe.arrival_probability):
        grad, = torch.autograd.grad(prob.sum(), train, retain_graph=True)
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    changed = design["heads"]["train_departure"] | {"mode": "adaptive"}
    with pytest.raises(ValueError, match="reported-delay"):
        PredictionHeads(design | {"heads": design["heads"] | {"train_departure": changed}})


class HistoryLoader:
    event_cutoffs = np.array([16, 24, 53, 120])
    minute = staticmethod(int)

    def __init__(self, contract):
        self.contract = contract

    def get_node_snapshot(self, minute, mode, *, train_run_ids):
        ids = (7, 9) if train_run_ids is None else tuple(train_run_ids)
        return synthetic_snapshot(self.contract, minute=minute, train_ids=ids) | {"mode": mode}


def test_full_model_inventory_gradients_and_deterministic_round_trip(contract, design, tmp_path):
    model = DHSTGN(contract, design).eval()
    graph, issued = fixture(contract)
    history = HistoryPreparer(HistoryLoader(contract), contract, design).prepare(graph)
    output = model(graph, history, issued)
    assert output.issued is issued
    heads = output.heads
    registered = [p for _, p in model.named_parameters(remove_duplicate=False)]
    assert len({id(p) for p in registered}) == len(registered)
    assert sum(p.numel() for p in registered) == 2171943
    assert sum(p.numel() for p in model.queries.parameters()) == 86064
    assert sum(p.numel() for p in model.heads.parameters()) == 903
    losses = (-heads.arrival.reported_log_likelihood(torch.tensor([1., 59.])).mean(),
              -heads.station.station_log_likelihood(torch.tensor([0., .125, 98.])).mean(),
              heads.severe.logit.square().mean(), heads.severe.arrival_probability.mean())
    sum(losses).backward()
    encoder = model.encoder.spatial_temporal
    for part in (model.queries.train_mlp, model.queries.station_mlp, model.heads.arrival, model.heads.station,
                 model.heads.severe, model.encoder.hierarchy.bottom_up, model.encoder.hierarchy.top_down,
                 encoder.fusion, encoder.temporal, encoder.spatial.layers, encoder.spatial.edge_encoder,
                 encoder.spatial.input_representation):
        gradients = [p.grad for p in part.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert any(g.abs().sum() > 0 for g in gradients)
    d = output.summarize()
    assert d.departure_reported_interval is d.arrival_reported_interval
    assert heads.departure.candidate_timing(d.arrival_reported_interval.median.float()).etd_valid.tolist() == [True, False]
    path = tmp_path / "task12.pt"
    torch.save(model.state_dict(), path)
    alternate = DHSTGN(contract, design).eval()
    alternate.load_state_dict(torch.load(path, weights_only=True))
    with torch.no_grad():
        for other in (model, alternate):
            again = other(graph, history, issued)
            assert torch.equal(again.heads.arrival.mu, heads.arrival.mu)
            assert torch.equal(again.heads.station.mu, heads.station.mu)
            assert torch.equal(again.heads.severe.logit, heads.severe.logit)


def test_independent_batch_and_future_label_invariance(contract, design, monkeypatch):
    first, a = fixture(contract)
    second, b = fixture(contract, minute=121, event=True)
    graph = batch_samples([GraphSample(first, a.train_queries), GraphSample(second, b.train_queries)])
    issued = batch_issued_forecasts(graph, (a, b))
    changed = replace(graph, supervision=Supervision(TensorRows({"arrival_delay_minutes": torch.full((4,), 999.)}, {})))
    history = HistoryPreparer(HistoryLoader(contract), contract, design)
    histories = tuple(history.prepare(item) for item in (first, second))
    original_get = GraphBatch.__getattribute__

    def forbid_future(instance, name):
        assert name != "supervision", "Forecast tried to access realized supervision"
        return original_get(instance, name)

    monkeypatch.setattr(GraphBatch, "__getattribute__", forbid_future)
    model = DHSTGN(contract, design).eval()
    with torch.no_grad():
        before = model(graph, histories, issued).heads
        after = model(changed, histories, issued).heads
        solo_a = model(first, histories[0], a).heads
        solo_b = model(second, histories[1], b).heads
    for part, fields in (("arrival", ("zero_logit", "mu", "sigma")), ("station", ("zero_logit", "mu", "sigma")),
                         ("severe", ("logit", "arrival_probability"))):
        for field in fields:
            value = getattr(getattr(before, part), field)
            assert torch.equal(value, getattr(getattr(after, part), field))
            expected = torch.cat([getattr(getattr(solo, part), field) for solo in (solo_a, solo_b)])
            torch.testing.assert_close(value, expected, atol=5e-6, rtol=4e-5)
