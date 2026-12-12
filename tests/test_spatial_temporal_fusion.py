"""Verify Task 10 equations, source alignment and gradient flow."""

from dataclasses import replace

import numpy as np
import pytest
import torch
import yaml

from scripts.validate_learning_environment import ROOT, synthetic_snapshot
from src.learning.data.batching import GraphSample, batch_samples
from src.learning.data.input_validation import FrozenContract, NODE_WIDTHS
from src.learning.data.tensor_adapter import TensorAdapter
from src.learning.models.spatial_temporal_fusion import SpatialTemporalEncoder, SpatialTemporalFusion
from src.learning.models.temporal_history import HistoryPreparer


ATOL, RTOL = 3e-6, 3e-5


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def design():
    return yaml.safe_load((ROOT / "configs/model_design.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def contract():
    return FrozenContract.read(ROOT)


@pytest.fixture(autouse=True)
def fixed_initialization():
    with torch.random.fork_rng(devices=[]):
        torch.random.manual_seed(10)
        yield


def snapshot(contract, *, minute=120, train=(7, 9), station=(1, 4, 8)):
    return TensorAdapter(contract).convert(
        synthetic_snapshot(contract, minute=minute, train_ids=train, station_ids=station),
    )


def latents(inputs):
    return {kind: torch.randn(inputs.graph[kind].num_nodes, 128) for kind in NODE_WIDTHS}


def fuse(model, inputs, spatial, temporal, **options):
    return model(spatial, temporal, spatial_inputs=inputs, temporal_inputs=inputs, **options)


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)


def reference(model, kind, spatial, temporal, present):
    gate, norm = model.gates[kind], model.norms[kind]
    # Evaluate the two gate blocks and LayerNorm without using either production module.
    left, right = gate.weight.split(128, dim=1)
    logits = torch.einsum("nd,hd->nh", spatial, left) + torch.einsum("nd,hd->nh", temporal, right) + gate.bias
    probability = (1 + (logits * .5).tanh()) * .5
    mixture = probability * spatial + (1 - probability) * temporal
    centered = mixture - mixture.mean(dim=1, keepdim=True)
    normalized = centered * (centered.square().mean(dim=1, keepdim=True) + norm.eps).rsqrt()
    return (normalized * norm.weight + norm.bias).masked_fill(~present[:, None], 0), probability


def test_gate_equations_shapes_statistics_and_parameterization(contract, design):
    inputs = snapshot(contract)
    fusion = SpatialTemporalFusion(design).eval()
    spatial, temporal = latents(inputs), latents(inputs)
    dimensions = {}
    for kind, gate in fusion.gates.items():
        assert gate.weight.shape == (128, 256) and gate.bias.shape == (128,)
        assert torch.count_nonzero(gate.bias) == 0
        assert fusion.norms[kind].weight.shape == fusion.norms[kind].bias.shape == (128,)
        assert fusion.norms[kind].eps == design["layer_norm_epsilon"]
        gate.register_forward_hook(lambda _, args, result, kind=kind:
                                   dimensions.update({kind: (args[0].shape, result.shape)}))
    assert fusion.gates["train_node"].weight is not fusion.gates["station_node"].weight
    assert fusion.norms["train_node"].weight is not fusion.norms["station_node"].weight
    with torch.no_grad():
        fusion.norms["station_node"].weight.copy_(torch.linspace(.5, 1.5, 128))
        fusion.norms["station_node"].bias.fill_(.3)
    result, stats = fuse(fusion, inputs, spatial, temporal, diagnostics=True)
    for kind in NODE_WIDTHS:
        rows = inputs.graph[kind].num_nodes
        assert dimensions[kind] == ((rows, 256), (rows, 128))
        expected, gate = reference(fusion, kind, spatial[kind], temporal[kind], inputs.graph[kind].presence)
        assert result[kind].shape == (rows, 128)
        close(result[kind], expected)
        assert ((gate >= 0) & (gate <= 1)).all()
        assert stats[kind].present_rows == rows and not stats[kind].mean.requires_grad
        close(stats[kind].mean, gate.mean())


@pytest.mark.parametrize("bias,expected", [(35., "spatial"), (-35., "temporal"), (0., "balanced"), (3e38, "extreme")])
def test_dominance_balance_and_extreme_finite_gate_logits(contract, design, bias, expected):
    inputs = snapshot(contract)
    fusion = SpatialTemporalFusion(design)
    spatial, temporal = latents(inputs), latents(inputs)
    with torch.no_grad():
        for gate in fusion.gates.values():
            gate.weight.zero_()
            gate.bias.fill_(bias)
            if expected == "extreme":
                gate.bias[1::2] = -bias
    outputs, stats = fuse(fusion, inputs, spatial, temporal, diagnostics=True)
    for kind in NODE_WIDTHS:
        if expected == "extreme":
            mixed = spatial[kind].clone()
            mixed[:, 1::2] = temporal[kind][:, 1::2]
            close(stats[kind].low_fraction, torch.tensor(.5))
            close(stats[kind].high_fraction, torch.tensor(.5))
        else:
            mixed = {"spatial": spatial[kind], "temporal": temporal[kind],
                     "balanced": .5 * (spatial[kind] + temporal[kind])}[expected]
        close(outputs[kind], fusion.norms[kind](mixed))
        assert torch.isfinite(outputs[kind]).all()
    sum(rows[:, :7].square().sum() for rows in outputs.values()).backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in fusion.parameters())


def test_empty_type_and_absence_after_biased_normalization(contract, design):
    model = SpatialTemporalFusion(design)
    inputs = snapshot(contract, train=())
    inputs.graph["station_node"].presence[1] = False
    with torch.no_grad():
        model.norms["station_node"].bias.fill_(7)
    spatial, temporal = latents(inputs), latents(inputs)
    outputs, stats = fuse(model, inputs, spatial, temporal, diagnostics=True)
    assert outputs["train_node"].shape == (0, 128) and stats["train_node"].mean is None
    assert stats["station_node"].present_rows == 2 and not outputs["station_node"][1].any()
    assert outputs["station_node"][0].any()


def test_rejects_mismatched_types_sizes_devices_dtypes_and_rows(contract, design):
    model = SpatialTemporalFusion(design)
    inputs = snapshot(contract)
    values = latents(inputs)
    with pytest.raises(ValueError, match="node types"):
        fuse(model, inputs, values, {"train_node": values["train_node"]})
    with pytest.raises(ValueError, match="shapes"):
        fuse(model, inputs, values, values | {"train_node": values["train_node"][:, :127]})
    with pytest.raises(ValueError, match="floating-point dtype"):
        fuse(model, inputs, values, {k: v.double() for k, v in values.items()})
    with pytest.raises(ValueError, match="share a device"):
        fuse(model, inputs, values, {k: v.to("meta") for k, v in values.items()})
    other_time = snapshot(contract, minute=180)
    with pytest.raises(ValueError, match="snapshot identity"):
        model(values, values, spatial_inputs=inputs, temporal_inputs=other_time)
    wrong_order = replace(inputs, graph=inputs.graph.clone())
    wrong_order.graph["train_node"].global_index = inputs.graph["train_node"].global_index.flip(0)
    with pytest.raises(ValueError, match="row identities"):
        model(values, values, spatial_inputs=inputs, temporal_inputs=wrong_order)
    counterpart = replace(inputs, graph=inputs.graph.clone())
    assert torch.equal(model(values, values, spatial_inputs=inputs, temporal_inputs=counterpart)["train_node"],
                       fuse(model, inputs, values, values)["train_node"])


def test_gradient_to_both_inputs_and_independent_type_parameters(contract, design):
    model = SpatialTemporalFusion(design)
    inputs = snapshot(contract)
    spatial, temporal = latents(inputs), latents(inputs)
    for value in (*spatial.values(), *temporal.values()):
        value.requires_grad_()
    output = fuse(model, inputs, spatial, temporal)
    output["train_node"][:, :5].square().mean().backward()
    for values in (spatial, temporal):
        assert torch.isfinite(values["train_node"].grad).all() and values["train_node"].grad.abs().sum() > 0
        assert values["station_node"].grad is None
    for modules in (model.gates, model.norms):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in modules["train_node"].parameters())
        assert all(p.grad is None for p in modules["station_node"].parameters())


def test_node_permutation_equivariance(contract, design):
    model = SpatialTemporalFusion(design).eval()
    inputs = snapshot(contract)
    permuted = snapshot(contract, train=(9, 7), station=(8, 4, 1))
    spatial, temporal = latents(inputs), latents(inputs)
    result = fuse(model, inputs, spatial, temporal)
    other = fuse(model, permuted, {k: v.flip(0) for k, v in spatial.items()},
                 {k: v.flip(0) for k, v in temporal.items()})
    for kind in NODE_WIDTHS:
        close(other[kind], result[kind].flip(0))


class SyntheticHistoryLoader:
    event_cutoffs = np.array([16, 22, 57, 120])
    minute = staticmethod(int)

    def __init__(self, contract):
        self.contract = contract

    def get_node_snapshot(self, minute, mode, *, train_run_ids):
        ids = (7, 9) if train_run_ids is None else tuple(train_run_ids)
        return synthetic_snapshot(self.contract, minute=minute, train_ids=ids) | {"mode": mode}


def test_integrated_shared_projection_gradients_and_exact_parameter_count(contract, design):
    model = SpatialTemporalEncoder(contract, design).eval()
    inputs = snapshot(contract)
    history = HistoryPreparer(SyntheticHistoryLoader(contract), contract, design).prepare(inputs)
    projector = model.spatial.input_representation
    calls = []
    handle = projector.register_forward_hook(lambda _, args, output: calls.append(output))
    spatial, temporal = model.encode(inputs, history)
    handle.remove()
    assert len(calls) == 1
    with torch.no_grad():
        reference_spatial = model.spatial(inputs)
        reference_temporal = model.temporal(inputs, history, projector)
    for kind in NODE_WIDTHS:
        close(spatial[kind], reference_spatial[kind])
        close(temporal[kind], reference_temporal[kind])
    outputs = fuse(model.fusion, inputs, spatial, temporal)
    objective = sum(rows[:, :7].square().mean() for rows in outputs.values())
    station_paths = spatial["station_node"], temporal["station_node"]
    path_gradients = torch.autograd.grad(objective, station_paths, retain_graph=True)
    for rows, path_gradient in zip(station_paths, path_gradients, strict=True):
        contribution, = torch.autograd.grad(rows, projector.projections["station_node"].weight,
                                             grad_outputs=path_gradient, retain_graph=True)
        assert torch.isfinite(contribution).all() and contribution.abs().sum() > 0
    for kind in NODE_WIDTHS:
        spatial[kind].retain_grad()
        temporal[kind].retain_grad()
    objective.backward()
    for component in (model.spatial.edge_encoder, model.spatial.layers, model.temporal.regular,
                      model.temporal.event, projector, model.fusion):
        gradients = [p.grad for p in component.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients) and any(g.abs().sum() > 0 for g in gradients)
    assert all(torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0 for x in (*spatial.values(), *temporal.values()))
    registrations = [parameter for _, parameter in model.named_parameters(remove_duplicate=False)]
    assert len({id(parameter) for parameter in registrations}) == len(registrations)
    assert sum(parameter.numel() for parameter in registrations if parameter.requires_grad) == 1912044
    assert sum(parameter.numel() for parameter in model.fusion.parameters()) == 66304
    for kind in NODE_WIDTHS:
        assert sum(parameter.numel() for m in (model.fusion.gates[kind], model.fusion.norms[kind])
                   for parameter in m.parameters()) == 33152


def test_no_history_fallback_batch_isolation_and_round_trip(contract, design, tmp_path):
    prep = HistoryPreparer(SyntheticHistoryLoader(contract), contract, design)
    model = SpatialTemporalEncoder(contract, design).eval()
    first, second = snapshot(contract, minute=0, train=()), snapshot(contract)
    histories = tuple(map(prep.prepare, (first, second)))
    other_batch = batch_samples((GraphSample(second), GraphSample(first)))
    batch = batch_samples((GraphSample(first), GraphSample(second)))
    with torch.no_grad():
        spatial, temporal = model.encode(first, histories[0])
        current = model.spatial.input_representation(first)
        for kind in NODE_WIDTHS:
            assert torch.equal(temporal[kind], current[kind])
        first_result = model(first, histories[0])
        second_result = model(second, histories[1])
        batch_result = model(batch, histories)
        assert torch.equal(second_result["station_node"], model(second, histories[1])["station_node"])
        for kind in NODE_WIDTHS:
            close(batch_result[kind], torch.cat((first_result[kind], second_result[kind])))
            close(first_result[kind], reference(model.fusion, kind, spatial[kind], current[kind],
                                                first.graph[kind].presence)[0])
        with pytest.raises(ValueError, match="sample identities"):
            model.fusion(batch_result, batch_result, spatial_inputs=batch, temporal_inputs=other_batch)
        with pytest.raises(ValueError, match="different graph"):
            model(batch, tuple(reversed(histories)))
    state_path = tmp_path / "task10.pt"
    torch.save(model.state_dict(), state_path)
    restored = SpatialTemporalEncoder(contract, design).eval()
    restored.load_state_dict(torch.load(state_path, weights_only=True))
    with torch.no_grad():
        for kind, value in restored(second, histories[1]).items():
            assert torch.equal(value, second_result[kind])
