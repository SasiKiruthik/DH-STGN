"""Production temporal equations and cutoff-safe integration checks."""

from dataclasses import replace
import io
import math

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from scripts.validate_learning_environment import ROOT, synthetic_snapshot
from src.learning.data.batching import GraphSample, batch_samples
from src.learning.data.input_validation import FrozenContract
from src.learning.data.tensor_adapter import TensorAdapter
from src.learning.models.event_temporal_encoder import EventTemporalEncoder
from src.learning.models.gd_tcn import GatedTemporalBranch, GatedTemporalLayer
from src.learning.models.spatial_encoder import SpatialEncoder
from src.learning.models.temporal_encoder import MaskedBranchFusion, TemporalEncoder
from src.learning.models.temporal_history import BRANCHES, HistoryPreparer


ATOL, RTOL = 3e-6, 3e-5


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def contract():
    return FrozenContract.read(ROOT)


@pytest.fixture(scope="module")
def design():
    return yaml.safe_load((ROOT / "configs/model_design.yaml").read_text(encoding="utf-8"))


class HistoryLoader:
    """Only the frozen node-input surface is available to the preparer."""

    event_cutoffs = np.array([6, 9, 11, 21, 26, 35, 63, 83, 109, 130, 21600, 21661])
    minute = staticmethod(int)

    def __init__(self, contract):
        self.contract = contract
        self.calls = []

    def get_node_snapshot(self, minute, mode, *, train_run_ids):
        self.calls.append((minute, mode))
        raw = synthetic_snapshot(self.contract, train_ids=(9, 23, 7), station_ids=(8, 1, 4), minute=minute)
        train = raw["train_node"]
        train["presence"][2] = minute % 120 != 0
        category = minute % 23 + 1
        train["categorical"]["current_station_category"].fill(category)
        raw["station_node"]["categorical"]["hour_of_day"].fill(category)
        raw["active_run_indices"] = train["global_index"]
        if train_run_ids is not None:
            select = np.isin(train["global_index"], train_run_ids)
            for key in ("global_index", "presence", "x"):
                train[key] = train[key][select]
            train["categorical"] = {key: value[select] for key, value in train["categorical"].items()}
        return raw | {"mode": mode}


def sample(contract, minute=21660, train_ids=(7, 9, 27), station_ids=(1, 4, 8)):
    raw = synthetic_snapshot(contract, minute=minute, train_ids=train_ids, station_ids=station_ids)
    if minute % 60:
        raw["mode"] = "event_driven"
    return TensorAdapter(contract).convert(raw)


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("issue,recent,event", [
    (0, (), ()), (22, (0,), (6, 9, 11, 21)), (60, (0,), (6, 9, 11, 21, 26, 35)),
    (21660, tuple(range(20940, 21660, 60)), (11, 21, 26, 35, 63, 83, 109, 130, 21600)[-8:]),
    (21661, tuple(range(21000, 21720, 60)), (11, 21, 26, 35, 63, 83, 109, 130, 21600)[-8:]),
])
def test_strict_history_grid(contract, design, issue, recent, event):
    prep = HistoryPreparer(HistoryLoader(contract), contract, design)
    positions = prep.positions(issue)
    assert tuple(t for t, _ in positions["recent"]) == recent
    assert tuple(t for t, _ in positions["event"]) == event
    assert all(t < issue for entries in positions.values() for t, _ in entries)
    floor = issue - issue % 60
    for name, stride, cap in (("daily", 1440, 7), ("weekly", 10080, 3)):
        assert tuple(t for t, _ in positions[name]) == tuple(
            floor - j * stride for j in reversed(range(1, cap + 1)) if floor >= j * stride)
    assert len(prep.positions(43200)["weekly"]) == 3
    if issue == 22:
        history = prep.prepare(sample(contract, issue))
        assert history.offsets["event"].tolist() == [-16, -13, -11, -1]


def test_bounded_same_run_history_and_historical_categories(contract, design):
    loader = HistoryLoader(contract)
    prep = HistoryPreparer(loader, contract, design)
    current = sample(contract)
    assert current.identity.train_services == ("00123",) * 3
    bounded = prep.prepare(current)
    assert len(loader.calls) == len(set(loader.calls))
    loader.calls.clear()
    full = prep.prepare(current, restrict_runs=False, reuse_snapshots=False)
    assert len(loader.calls) == len(set(loader.calls)) + 1  # Seventh day equals first week.
    for name in BRANCHES:
        for kind in contract.nodes:
            left, right = bounded.branches[name][kind], full.branches[name][kind]
            assert torch.equal(left.numeric, right.numeric)
            assert torch.equal(left.presence, right.presence)
            for field in left.categories:
                assert torch.equal(left.categories[field], right.categories[field])
    recent = bounded.branches["recent"]["train_node"]
    assert recent.presence[:, 0].sum() == 6 and recent.presence[:, 1].all()
    assert not recent.presence[:, 2].any() and not recent.numeric[:, 2].any()
    prior = current.identity.cutoff_minute + bounded.offsets["recent"]
    assert torch.equal(recent.categories["current_station_category"][:, 1], prior % 23 + 1)
    assert torch.equal(bounded.branches["recent"]["station_node"].categories["hour_of_day"][:, 2], prior % 23 + 1)
    assert not current.graph["train_node"].category_current_station_category.any()
    assert bounded.to("cpu").identity is bounded.identity


def independent_regular(layer, values, presence):
    values = values.masked_fill(~presence.unsqueeze(-1), 0)
    dilation = layer.filter.dilation[0]
    output = []
    for step, value in enumerate(values):
        fields = []
        for conv in (layer.filter, layer.gate):
            total = conv.bias.expand_as(value)
            for lag in range(3):
                if step >= lag * dilation:
                    total = total + values[step - lag * dilation] @ conv.weight[:, :, 2 - lag].T
            fields.append(total)
        update = fields[0].tanh() * fields[1].sigmoid()
        if layer.training:
            update = layer.dropout(update)
        output.append(F.layer_norm(value + update, layer.norm.normalized_shape, layer.norm.weight,
                                   layer.norm.bias, layer.norm.eps).masked_fill(~presence[step, :, None], 0))
    return torch.stack(output)


@pytest.mark.parametrize("dilation", [1, 2, 4])
def test_exact_causal_filter_gate_mask_and_gradients(dilation):
    layer = GatedTemporalLayer(4, 3, dilation, .1, 1e-5).eval()
    values = torch.randn(12, 3, 4, requires_grad=True)
    mask = torch.ones(12, 3, dtype=torch.bool)
    mask[3, 1] = False
    mask[:, 2] = False
    result = layer(values, mask)
    assert result.shape == values.shape and layer.left_padding == 2 * dilation
    assert not result[~mask].any()
    close(result, independent_regular(layer, values, mask))
    changed = values.detach().clone()
    changed[6:] += 65
    close(layer(changed, mask)[:6], result[:6])
    result[..., 0].sum().backward()
    assert torch.isfinite(values.grad).all() and not values.grad[~mask].any()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())


def test_regular_interior_gap_readout_and_controlled_training_dropout():
    branch = GatedTemporalBranch(4, 3, [1, 2], .1, 1e-5)
    values = torch.randn(7, 3, 4)
    mask = torch.tensor([[1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]]).bool()
    # Identical retained dropout masks, independent of compact tensor shape.
    class ControlledDropout(nn.Module):
        def forward(self, gated):
            scale = (torch.arange(4) != 1).to(gated.dtype) / .9
            return gated * scale

    for layer in branch.layers:
        layer.dropout = ControlledDropout()
    sequence = branch.sequence(values, mask)
    expected = values
    for layer in branch.layers:
        expected = independent_regular(layer, expected, mask)
    close(sequence, expected)
    readout, available = branch(values, mask)
    close(readout[:2], torch.stack((sequence[4, 0], sequence[2, 1])))
    assert available.tolist() == [True, True, False] and not readout[2].any()
    compact, _ = branch(values[:, :2], mask[:, :2])
    close(compact, readout[:2])
    values = values[:0]
    assert not branch(values, mask[:0])[1].any()


def independent_event(model, values, presence, offsets):
    nodes = []
    emitted = torch.zeros_like(values)
    rate = F.softplus(model.theta)
    for node in range(values.shape[1]):
        previous = None
        state = torch.zeros_like(values[0, node])
        for step, minute in enumerate(offsets.tolist()):
            if not presence[step, node]:
                continue
            gap = 0 if previous is None else (minute - previous) / 60
            decayed = state * torch.exp(-rate * gap)
            vector = torch.cat((values[step, node], decayed, values.new_tensor([math.log1p(gap)])))
            candidate = (model.candidate.weight @ vector + model.candidate.bias).tanh()
            gate = (model.gate.weight @ vector + model.gate.bias).sigmoid()
            state = F.layer_norm(gate * candidate + (1 - gate) * decayed, (values.shape[-1],),
                                 model.norm.weight, model.norm.bias, model.norm.eps)
            emitted[step, node] = state
            previous = minute
        nodes.append(state if previous is None else state * torch.exp(rate * (previous / 60)))
    return torch.stack(nodes), emitted


def test_irregular_event_minute_22_matches_scalar_reference():
    encoder = EventTemporalEncoder(4, 60, 1e-5)
    with torch.no_grad():
        encoder.theta.copy_(torch.tensor([-35., -.5, 2., 35.]))
    values = torch.randn(4, 3, 4, requires_grad=True)
    mask = torch.tensor([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0]]).bool()
    offsets = torch.tensor([-16, -13, -11, -1])
    readout, availability, sequence = encoder(values, mask, offsets, return_sequence=True)
    expected, emitted = independent_event(encoder, values, mask, offsets)
    close(readout, expected)
    close(sequence, emitted)
    assert availability.tolist() == [True, True, False]
    assert not sequence[~mask].any() and not readout[2].any()
    assert torch.isfinite(F.softplus(encoder.theta)).all() and (F.softplus(encoder.theta) > 0).all()
    readout[:, 0].sum().backward()
    assert torch.isfinite(values.grad).all() and not values.grad[~mask].any()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters())
    empty, present = encoder(values[:0], mask[:0], offsets[:0])
    assert not empty.any() and not present.any()
    with pytest.raises(ValueError, match="Event offsets"):
        encoder(values, mask, torch.tensor([-16, -13, -11, 0]))


def test_masked_fusion_extreme_logits_and_exact_fallback():
    fusion = MaskedBranchFusion(4)
    with torch.no_grad():
        for branch, bias in zip(fusion.scorer, (3e38, -3e38, 2., 3.), strict=True):
            branch.weight.zero_()
            branch.bias.fill_(bias)
    readouts = torch.randn(5, 4, 4, requires_grad=True)
    current = torch.randn(5, 4, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1], [0, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]]).bool()
    presence = torch.tensor([1, 1, 1, 1, 0]).bool()
    result, info = fusion(readouts, mask, current, presence)
    close(info.weights.sum(dim=1), torch.tensor([1., 1., 1., 0., 0.]))
    close(info.weights[1, 2:], torch.tensor([2., 3.]).softmax(dim=0))
    assert not info.weights[~info.availability].any()
    assert torch.equal(result[0], readouts[0, 0]) and torch.equal(result[2], readouts[2, 1])
    assert torch.equal(result[3], current[3]) and not result[4].any()
    result.sum().backward()
    assert torch.isfinite(readouts.grad).all() and torch.isfinite(current.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in fusion.parameters())


def test_parameter_ownership_and_configuration(contract, design):
    spatial = SpatialEncoder(contract, design)
    temporal = TemporalEncoder(design)
    counts = [sum(p.numel() for p in component.parameters()) for component in
              (temporal.regular, temporal.event, temporal.fusion, temporal)]
    assert counts == [592896, 66432, 516, 659844]
    all_parameters = list(spatial.parameters()) + list(temporal.parameters())
    assert len({id(p) for p in all_parameters}) == len(all_parameters)
    assert sum(p.numel() for p in all_parameters) == 1845740
    assert [branch.receptive_field for branch in temporal.regular.values()] == [15, 7, 3]
    for branch, dilations in zip(temporal.regular.values(), ([1, 2, 4], [1, 2], [1]), strict=True):
        assert [layer.filter.dilation[0] for layer in branch.layers] == dilations
        for layer in branch.layers:
            assert layer.filter.kernel_size == layer.gate.kernel_size == (3,)
            assert layer.filter.weight is not layer.gate.weight and layer.dropout.p == .1
    assert temporal.event.candidate.in_features == temporal.event.gate.in_features == 257
    assert all(x.in_features == 128 and x.out_features == 1 for x in temporal.fusion.scorer)


def test_integration_sharing_invariance_and_state_dict(contract, design):
    spatial = SpatialEncoder(contract, design).eval()
    projector = spatial.input_representation
    temporal = TemporalEncoder(design).eval()
    preparer = HistoryPreparer(HistoryLoader(contract), contract, design)
    current = sample(contract)
    history = preparer.prepare(current)
    before = spatial(current)
    calls = []
    handle = projector.projections["train_node"].register_forward_hook(
        lambda layer, args, out: calls.append((id(layer.weight), args[0].ndim)))
    actual, info = temporal(current, history, projector, diagnostics=True)
    handle.remove()
    assert calls[0][1] == 2 and all(rank == 3 for _, rank in calls[1:])
    assert all(identity == id(projector.projections["train_node"].weight) for identity, _ in calls)
    expected = temporal(current, history, projector, compact=False, skip_empty=False)
    sum(value[:, :5].square().mean() for value in actual.values()).backward()
    for kind in contract.nodes:
        close(actual[kind], expected[kind])
        assert projector.projections[kind].weight.grad.abs().sum() > 0
        assert torch.equal(spatial(current)[kind], before[kind])
    assert projector.elapsed_affine.weight.grad.abs().sum() > 0
    cat = projector.categorical["current_station_category"].weight.grad
    assert cat[1:].abs().sum() > 0  # Current categories are all zero.
    assert torch.equal(actual["train_node"][2], projector(current)["train_node"][2])
    assert not info["train_node"].weights[2].any()
    blank = sample(contract, minute=0, train_ids=())
    blank_history = preparer.prepare(blank)
    checkpoint = io.BytesIO()
    torch.save(temporal.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = TemporalEncoder(design).eval()
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    with torch.no_grad():
        for kind, value in temporal(blank, blank_history, projector).items():
            assert torch.equal(value, projector(blank)[kind])
        for kind, value in restored(current, history, projector).items():
            assert torch.equal(value, actual[kind])
        permuted = sample(contract, train_ids=(27, 7, 9), station_ids=(8, 1, 4))
        # The synthetic fixture uses row rank for x. Restore each node's own values.
        for kind in contract.nodes:
            permuted.graph[kind].x.copy_(current.graph[kind].x[[2, 0, 1]])
        permutation = temporal(permuted, preparer.prepare(permuted), projector)
        for kind, value in permutation.items():
            close(value, actual[kind][[2, 0, 1]])


def test_batch_isolation_and_skip_entire_branch(contract, design):
    temporal = TemporalEncoder(design).eval()
    projector = SpatialEncoder(contract, design).input_representation.eval()
    prep = HistoryPreparer(HistoryLoader(contract), contract, design)
    samples = (sample(contract, minute=22), sample(contract))
    histories = tuple(prep.prepare(graph) for graph in samples)
    second = histories[1]
    weekly = second.branches["weekly"]
    weekly_train = replace(weekly["train_node"], presence=torch.zeros_like(weekly["train_node"].presence))
    second = replace(second, branches=second.branches | {"weekly": weekly | {"train_node": weekly_train}})
    histories = histories[0], second
    batch = batch_samples([GraphSample(graph) for graph in samples]).to("cpu")
    calls = []
    handle = temporal.regular["weekly"].register_forward_hook(lambda *args: calls.append(True))
    combined, info = temporal(batch, histories, projector, diagnostics=True)
    handle.remove()
    assert len(calls) == 1
    for kind, masks in info.items():
        if kind == "train_node":
            assert not masks.availability[:, 2].any()
        else:
            assert masks.availability[:, 2].tolist() == [False] * 3 + [True] * 3
    for kind in contract.nodes:
        close(combined[kind], torch.cat([temporal(graph, history, projector)[kind]
                                         for graph, history in zip(samples, histories, strict=True)]))
    with pytest.raises(ValueError, match="different graph"):
        temporal(batch, tuple(reversed(histories)), projector)


def test_compaction_preserves_temporal_and_projection_gradients(contract, design):
    temporal = TemporalEncoder(design).eval()
    projector = SpatialEncoder(contract, design).input_representation.eval()
    prep = HistoryPreparer(HistoryLoader(contract), contract, design)
    current = sample(contract)
    history = prep.prepare(current)
    weekly = history.branches["weekly"]
    blank = replace(weekly["train_node"], presence=torch.zeros_like(weekly["train_node"].presence))
    history = replace(history, branches=history.branches | {"weekly": weekly | {"train_node": blank}})
    parameters = tuple(temporal.parameters()) + tuple(projector.parameters())

    def gradients(**options):
        result = temporal(current, history, projector, **options)
        loss = sum(value[:, :7].square().sum() for value in result.values())
        return torch.autograd.grad(loss, parameters, allow_unused=True)

    for left, right, parameter in zip(gradients(), gradients(compact=False, skip_empty=False),
                                       parameters, strict=True):
        close(left if left is not None else torch.zeros_like(parameter),
              right if right is not None else torch.zeros_like(parameter))
