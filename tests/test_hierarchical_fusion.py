"""Independent reference and integration checks for simultaneous hierarchy."""

from dataclasses import replace

import numpy as np
import pytest
import torch
import yaml

from scripts.validate_learning_environment import ROOT, synthetic_snapshot
from src.learning.data.batching import GraphBatch, GraphSample, batch_samples
from src.learning.data.input_validation import EDGE_WIDTHS, NODE_WIDTHS, FrozenContract
from src.learning.data.tensor_adapter import TensorAdapter
from src.learning.models.hierarchical_fusion import (
    BOTTOM_UP, HIERARCHICAL_RELATIONS, TOP_DOWN, HierarchicalEncoder, HierarchicalFusion,
)
from src.learning.models.temporal_history import HistoryPreparer


ATOL, RTOL = 3e-6, 3e-5


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2111)
        yield


@pytest.fixture(scope="module")
def contract():
    return FrozenContract.read(ROOT)


@pytest.fixture(scope="module")
def design():
    return yaml.safe_load((ROOT / "configs/model_design.yaml").read_text(encoding="utf-8"))


def snapshot(contract, *, minute=120, train=(7, 9, 12), station=(1, 4, 8)):
    raw = synthetic_snapshot(contract, minute=minute, train_ids=train, station_ids=station)
    if train and station:
        raw["relations"][TOP_DOWN[0]]["edge_index"][1, 0] = 0
    return TensorAdapter(contract).convert(raw)


def features(inputs):
    nodes = {kind: torch.randn(inputs.graph[kind].num_nodes, 128) for kind in NODE_WIDTHS}
    edges = {rel: torch.randn(inputs.graph[rel].num_edges, 32) for rel in HIERARCHICAL_RELATIONS}
    return nodes, edges


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)


def reference(direction, inputs, fused, encoded):
    """Treat each destination independently and evaluate each edge occurrence explicitly."""
    graph = inputs.graph
    source, target = direction.source_kind, direction.target_kind
    result = fused[target].masked_fill(~graph[target].presence[:, None], 0).clone()
    weights = {rel: result.new_zeros(graph[rel].num_edges) for rel in direction.relations}
    with torch.no_grad():
        for i in range(len(result)):
            logits, values, rows = [], [], []
            for rel in direction.relations:
                r = rel[1]
                for e, (j, dst) in enumerate(graph[rel].edge_index.T.tolist()):
                    if dst != i or not (graph[source].presence[j] and graph[target].presence[i]):
                        continue
                    z = (direction.source_projection.weight @ fused[source][j]
                         + direction.target_projection.weight @ fused[target][i]
                         + direction.edge_projections[r].weight @ encoded[rel][e])
                    logit = (direction.scorer.weight[0] * z.tanh()).sum() + direction.relation_bias[r]
                    logits.append(logit)
                    values.append(direction.value_projections[r].weight @ fused[source][j])
                    rows.append((rel, e))
            if not rows:
                continue
            probabilities = torch.softmax(torch.stack(logits), dim=0)
            for (rel, index), probability in zip(rows, probabilities, strict=True):
                weights[rel][index] = probability
            message = (probabilities[:, None] * torch.stack(values)).sum(dim=0)
            gate_arg = direction.gate.weight @ torch.cat((fused[target][i], message)) + direction.gate.bias
            gate = .5 * (1 + (.5 * gate_arg).tanh())
            residual = fused[target][i] + gate * message
            centered = residual - residual.mean()
            result[i] = centered * (centered.square().mean() + direction.norm.eps).rsqrt() * direction.norm.weight
            result[i] += direction.norm.bias
    return result, weights


@pytest.mark.parametrize("name,relations", [("bottom_up", BOTTOM_UP), ("top_down", TOP_DOWN)])
def test_independent_fp32_reference_joint_attention_and_parallel_visits(contract, design, name, relations):
    inputs = snapshot(contract)
    model = HierarchicalFusion(design)
    fused, encoded = features(inputs)
    out, stats = model(fused, inputs, encoded, diagnostics=True)
    direction = getattr(model, name)
    expected, weights = reference(direction, inputs, fused, encoded)
    assert out[direction.target_kind].shape == fused[direction.target_kind].shape
    close(out[direction.target_kind], expected)
    evidence = stats[name]
    assert evidence.incoming_counts.tolist() == [3, 0, 0]
    close(evidence.attention_sums, torch.tensor([1., 0., 0.]))
    close(sum(evidence.attention_by_relation.values()), evidence.attention_sums)
    assert all(0 < weight.sum() < 1 for weight in evidence.attention_by_relation.values())
    for rel in relations:
        close(evidence.attention_weights[rel], weights[rel])
        assert not evidence.attention_weights[rel].requires_grad
    scheduled = relations[1]
    assert inputs.graph[scheduled].scheduled_visit_id.tolist() == [101, 102]
    assert torch.equal(inputs.graph[scheduled].edge_index[:, 0], inputs.graph[scheduled].edge_index[:, 1])
    assert len(evidence.attention_weights[scheduled]) == 2
    assert not torch.equal(evidence.attention_weights[scheduled][0], evidence.attention_weights[scheduled][1])
    assert torch.equal(out[direction.target_kind][1:], fused[direction.target_kind][1:])
    assert not evidence.gate.mean.requires_grad and 0 <= evidence.gate.mean <= 1


def test_parameter_inventory_direction_sharing_and_relation_independence(contract, design):
    system = HierarchicalEncoder(contract, design)
    bottom, top = system.hierarchy.bottom_up, system.hierarchy.top_down
    for direction in (bottom, top):
        assert sum(p.numel() for p in direction.parameters()) == 86466
        assert direction.source_projection.weight.shape == direction.target_projection.weight.shape == (64, 128)
        assert direction.scorer.weight.shape == (1, 64)
        assert direction.gate.weight.shape == (128, 256)
        assert direction.norm.eps == design["layer_norm_epsilon"]
        edge, value = list(direction.edge_projections.values()), list(direction.value_projections.values())
        assert edge[0].weight.shape == edge[1].weight.shape == (64, 32)
        assert value[0].weight.shape == value[1].weight.shape == (128, 128)
        assert edge[0].weight is not edge[1].weight and value[0].weight is not value[1].weight
        assert len(direction.relation_bias) == 2 and all(x.ndim == 0 for x in direction.relation_bias.values())
        assert all(m.bias is None for m in (*edge, *value, direction.source_projection, direction.target_projection,
                                            direction.scorer))
        calls = []
        handles = [m.register_forward_hook(lambda *args: calls.append(True))
                   for m in (direction.source_projection, direction.target_projection)]
        inputs = snapshot(contract)
        fused, encoded = features(inputs)
        system.hierarchy(fused, inputs, encoded)
        assert len(calls) == 2
        for handle in handles:
            handle.remove()
    assert bottom.gate.weight is not top.gate.weight and bottom.norm.weight is not top.norm.weight
    registrations = [p for _, p in system.named_parameters(remove_duplicate=False)]
    assert len({id(p) for p in registrations}) == len(registrations)
    assert sum(p.numel() for p in registrations if p.requires_grad) == 2084976


def test_extreme_finite_attention_and_singleton(contract, design):
    model = HierarchicalFusion(design)
    inputs = snapshot(contract)
    # The observed edge reaches a second station and has a one-edge segment there.
    inputs.graph[BOTTOM_UP[0]].edge_index[1, 0] = 1
    fused, encoded = features(inputs)
    with torch.no_grad():
        model.bottom_up.relation_bias[BOTTOM_UP[0][1]].fill_(-3e38)
        model.bottom_up.relation_bias[BOTTOM_UP[1][1]].fill_(3e38)
        model.top_down.relation_bias[TOP_DOWN[0][1]].fill_(-3e38)
        model.top_down.relation_bias[TOP_DOWN[1][1]].fill_(3e38)
    out, info = model(fused, inputs, encoded, diagnostics=True)
    close(info["bottom_up"].attention_weights[BOTTOM_UP[0]], torch.ones(1))
    close(info["bottom_up"].attention_weights[BOTTOM_UP[1]], torch.full((2,), .5))
    close(info["top_down"].attention_weights[TOP_DOWN[0]], torch.zeros(1))
    close(info["top_down"].attention_weights[TOP_DOWN[1]], torch.full((2,), .5))
    assert all(torch.isfinite(y).all() for y in out.values())
    sum(y[:, :5].square().sum() for y in out.values()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_covered_zero_message_and_uncovered_exact_identity(contract, design):
    model = HierarchicalFusion(design)
    inputs = snapshot(contract)
    fused, encoded = features(inputs)
    gate_sizes = []
    for direction in (model.bottom_up, model.top_down):
        direction.gate.register_forward_pre_hook(lambda _, args: gate_sizes.append(args[0].shape))
        for value in direction.value_projections.values():
            with torch.no_grad():
                value.weight.zero_()
    out, stats = model(fused, inputs, encoded, diagnostics=True)
    for name in ("bottom_up", "top_down"):
        module = getattr(model, name)
        kind = module.target_kind
        assert stats[name].coverage.tolist() == [True, False, False]
        close(out[kind][:1], module.norm(fused[kind][:1]))
        assert torch.equal(out[kind][1:], fused[kind][1:])
        assert not torch.equal(out[kind][0], fused[kind][0])
    assert gate_sizes == [(1, 256), (1, 256)]


@pytest.mark.parametrize("train,station", [((), (4,)), ((7,), ()), ((), ())])
def test_empty_node_types_and_relation_stores(contract, design, train, station):
    inputs = snapshot(contract, train=train, station=station)
    model = HierarchicalFusion(design)
    fused, encoded = features(inputs)
    out, info = model(fused, inputs, encoded, diagnostics=True)
    assert all(torch.equal(out[k], fused[k]) for k in NODE_WIDTHS)
    assert all(not row.coverage.any() and row.gate.mean is None for row in info.values())
    assert all(not w.numel() for row in info.values() for w in row.attention_weights.values())


def test_presence_masks_remove_active_messages_and_coverage(contract, design):
    inputs = snapshot(contract)
    inputs.graph["train_node"].presence[0] = False
    model = HierarchicalFusion(design)
    fused, encoded = features(inputs)
    out, info = model(fused, inputs, encoded, diagnostics=True)
    assert not out["train_node"][0].any()
    assert torch.equal(out["train_node"][1:], fused["train_node"][1:])
    assert torch.equal(out["station_node"], fused["station_node"])
    assert all(not row.coverage.any() and all(not v.any() for v in row.attention_weights.values())
               for row in info.values())


def test_simultaneous_updates_and_a6_to_a8(contract, design):
    inputs = snapshot(contract)
    model = HierarchicalFusion(design)
    fused, encoded = features(inputs)
    full = model(fused, inputs, encoded)
    a6, a6_stats = model(fused, inputs, encoded, bottom_up=False, diagnostics=True)
    a7, a7_stats = model(fused, inputs, encoded, top_down=False, diagnostics=True)
    a8 = model(fused, inputs, encoded, bottom_up=False, top_down=False)
    assert torch.equal(a6["station_node"], fused["station_node"]) and not a6_stats["bottom_up"].coverage.any()
    assert torch.equal(a7["train_node"], fused["train_node"]) and not a7_stats["top_down"].coverage.any()
    assert torch.equal(a6["train_node"], full["train_node"]) and torch.equal(a7["station_node"], full["station_node"])
    assert all(torch.equal(a8[k], fused[k]) for k in NODE_WIDTHS)
    sequential = model(a7, inputs, encoded, bottom_up=False)
    assert not torch.allclose(sequential["train_node"][0], full["train_node"][0])


@pytest.mark.parametrize("reorder_nodes,reorder_edges", [(True, False), (False, True), (True, True)])
def test_node_equivariance_and_edge_permutation_invariance(contract, design, reorder_nodes, reorder_edges):
    model = HierarchicalFusion(design).eval()
    inputs = snapshot(contract)
    fused, encoded = features(inputs)
    graph = inputs.graph
    other = graph.clone()
    permutation = {kind: torch.arange(graph[kind].num_nodes) for kind in NODE_WIDTHS}
    if reorder_nodes:
        permutation = {kind: order.flip(0) for kind, order in permutation.items()}
    inverse = {kind: order.argsort() for kind, order in permutation.items()}
    for kind, order in permutation.items():
        for field, tensor in graph[kind].items():
            if torch.is_tensor(tensor):
                other[kind][field] = tensor[order]
    other_edges = {}
    for rel in EDGE_WIDTHS:
        order = torch.arange(graph[rel].num_edges)
        if reorder_edges:
            order = order.flip(0)
        for field, tensor in graph[rel].items():
            if field != "edge_index":
                other[rel][field] = tensor[order]
        src, dst = graph[rel].edge_index[:, order]
        other[rel].edge_index = torch.stack((inverse[rel[0]][src], inverse[rel[2]][dst]))
        if rel in encoded:
            other_edges[rel] = encoded[rel][order]
    identities = {kind: tuple(inputs.identity.identities[kind][i] for i in order)
                  for kind, order in permutation.items()}
    remapped = replace(inputs.identity, identities=identities, global_to_local={
        kind: {int(key): idx for idx, key in enumerate(other[kind].global_index)} for kind in NODE_WIDTHS
    })
    out = model(fused, inputs, encoded)
    permuted = model({k: v[permutation[k]] for k, v in fused.items()}, replace(inputs, graph=other, identity=remapped),
                     other_edges)
    for kind in NODE_WIDTHS:
        close(permuted[kind], out[kind][permutation[kind]])


def test_batch_equivalence_no_cross_sample_exchange_or_supervision(contract, design, monkeypatch):
    one, two = snapshot(contract), snapshot(contract, minute=180)
    batch = batch_samples([GraphSample(one), GraphSample(two)])
    owner = GraphBatch.__getattribute__

    def guard(self, name):
        assert name not in ("queries", "supervision"), f"Unexpected supervision read: {name}"
        return owner(self, name)

    monkeypatch.setattr(GraphBatch, "__getattribute__", guard)
    a, x = features(one)
    b, y = features(two)
    together = {kind: torch.cat((a[kind], b[kind])) for kind in NODE_WIDTHS}
    encoded = {rel: torch.cat((x[rel], y[rel])) for rel in HIERARCHICAL_RELATIONS}
    model = HierarchicalFusion(design).eval()
    result = model(together, batch, encoded)
    one_out, two_out = model(a, one, x), model(b, two, y)
    changed = model({kind: torch.cat((a[kind], b[kind] + 9)) for kind in NODE_WIDTHS}, batch, encoded)
    for kind in NODE_WIDTHS:
        close(result[kind], torch.cat((one_out[kind], two_out[kind])))
        close(changed[kind][:len(a[kind])], one_out[kind])
    crossed = replace(batch, graph=batch.graph.clone(), queries=None, supervision=None)
    crossed.graph[BOTTOM_UP[0]].edge_index[1, 0] += len(a["station_node"])
    with pytest.raises(ValueError, match="crosses batch samples"):
        model(together, crossed, encoded)


def test_validation_of_shapes_orders_and_encoded_edge_provenance(contract, design):
    inputs = snapshot(contract)
    model = HierarchicalFusion(design)
    fused, encoded = features(inputs)
    with pytest.raises(ValueError, match="node rows"):
        model(fused | {"train_node": fused["train_node"][:, :127]}, inputs, encoded)
    with pytest.raises(ValueError, match="edge rows"):
        model(fused, inputs, encoded | {BOTTOM_UP[0]: encoded[BOTTOM_UP[0]][:, :31]})
    with pytest.raises(ValueError, match="edge dtype"):
        model(fused, inputs, encoded | {BOTTOM_UP[0]: encoded[BOTTOM_UP[0]].double()})
    with pytest.raises(ValueError, match="snapshot identity"):
        model(fused, inputs, encoded, fused_inputs=snapshot(contract, minute=180))
    other = replace(inputs, graph=inputs.graph.clone())
    other.graph["train_node"].global_index = other.graph["train_node"].global_index.flip(0)
    with pytest.raises(ValueError, match="node order"):
        model(fused, inputs, encoded, fused_inputs=other)
    other = replace(inputs, graph=inputs.graph.clone())
    store = other.graph[BOTTOM_UP[1]]
    store.scheduled_visit_id = store.scheduled_visit_id.flip(0)
    with pytest.raises(ValueError, match="visit identities"):
        model(fused, inputs, encoded, edge_inputs=other)


def test_gradients_to_source_destination_edges_in_both_directions(contract, design):
    inputs = snapshot(contract)
    model = HierarchicalFusion(design)
    fused, encoded = features(inputs)
    for value in (*fused.values(), *encoded.values()):
        value.requires_grad_()
    out = model(fused, inputs, encoded)
    for kind in NODE_WIDTHS:
        gradients = torch.autograd.grad(out[kind][0, :9].square().sum(), tuple(fused.values()), retain_graph=True)
        assert all(torch.isfinite(grad).all() and grad.abs().sum() > 0 for grad in gradients)
    sum(v[:, :9].square().mean() for v in out.values()).backward()
    assert all(torch.isfinite(v.grad).all() and v.grad.abs().sum() > 0 for v in encoded.values())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


class HistoryLoader:
    event_cutoffs = np.array([17, 23, 54, 120])
    minute = staticmethod(int)

    def __init__(self, contract):
        self.contract = contract

    def get_node_snapshot(self, minute, mode, *, train_run_ids):
        ids = (7, 9, 12) if train_run_ids is None else tuple(train_run_ids)
        return synthetic_snapshot(self.contract, minute=minute, train_ids=ids) | {"mode": mode}


def test_integrated_edge_reuse_upstream_gradients_and_checkpoint(contract, design, tmp_path):
    inputs = snapshot(contract)
    model = HierarchicalEncoder(contract, design).eval()
    history = HistoryPreparer(HistoryLoader(contract), contract, design).prepare(inputs)
    spatial = model.spatial_temporal.spatial
    encoded_calls, layer_inputs, current_calls = [], [], []
    handles = [spatial.edge_encoder.register_forward_hook(lambda _, args, out: encoded_calls.append(out)),
               spatial.input_representation.register_forward_hook(lambda *args: current_calls.append(True))]
    handles += [layer.register_forward_pre_hook(lambda _, args: layer_inputs.append(args[2]))
                for layer in spatial.layers]
    fused, encoded = model.encode(inputs, history)
    for handle in handles:
        handle.remove()
    assert len(encoded_calls) == len(current_calls) == 1
    assert encoded_calls[0] is encoded and all(item is encoded for item in layer_inputs)
    with torch.no_grad():
        legacy = model.spatial_temporal(inputs, history)
    for kind in NODE_WIDTHS:
        close(fused[kind], legacy[kind])
    out = model.hierarchy(fused, inputs, encoded)
    # Isolate hierarchy's direct edge path from SHGT's parallel use of the shared embeddings.
    isolated = model.hierarchy({kind: rows.detach() for kind, rows in fused.items()}, inputs, encoded)
    edge_weight = spatial.edge_encoder.projections["scheduled_to_visit"].weight
    direct, = torch.autograd.grad(isolated["station_node"][:, :9].square().sum(), edge_weight, retain_graph=True)
    assert torch.isfinite(direct).all() and direct.abs().sum() > 0
    sum(rows[:, :9].square().sum() for rows in out.values()).backward()
    for part in (model.hierarchy.bottom_up, model.hierarchy.top_down, model.spatial_temporal.fusion,
                 spatial.layers, spatial.edge_encoder, spatial.input_representation, model.spatial_temporal.temporal):
        grads = [p.grad for p in part.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(grad).all() for grad in grads)
        assert any(grad.abs().sum() > 0 for grad in grads)
    path = tmp_path / "task11.pt"
    torch.save(model.state_dict(), path)
    restored = HierarchicalEncoder(contract, design).eval()
    restored.load_state_dict(torch.load(path, weights_only=True))
    with torch.no_grad():
        for kind, values in restored(inputs, history).items():
            assert torch.equal(values, model(inputs, history)[kind])
            assert torch.equal(values, out[kind])
