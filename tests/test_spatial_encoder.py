"""Task 8 production equations and the frozen graph boundary."""

import math

import pytest
import torch
from torch.nn import functional as F

from scripts.validate_learning_environment import ROOT, synthetic_snapshot
from src.learning.data.batching import GraphSample, batch_samples
from src.learning.data.device_utils import cpu_profile
from src.learning.data.input_validation import EDGE_WIDTHS, NODE_WIDTHS, FrozenContract
from src.learning.data.tensor_adapter import TensorAdapter
from src.learning.models.shgt import segment_softmax
from src.learning.models.spatial_encoder import SpatialEncoder


ATOL = 3e-6
RTOL = 3e-5


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(cpu_profile(ROOT)["torch_num_threads"])
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def adapter():
    return TensorAdapter(FrozenContract.read(ROOT))


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2026)
        return SpatialEncoder.from_release(ROOT)


@pytest.fixture
def sample(adapter):
    return adapter.convert(synthetic_snapshot(adapter.contract))


def compare_nodes(actual, expected):
    assert actual.keys() == expected.keys() == NODE_WIDTHS.keys()
    for kind in actual:
        torch.testing.assert_close(actual[kind], expected[kind], atol=ATOL, rtol=RTOL)


def parameters(module):
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def test_parameter_inventory_and_types(model):
    projection, edge = model.input_representation, model.edge_encoder
    expected_embeddings = {
        "train_service_category": (3494, 32), "current_station_category": (4578, 8),
        "station_code": (4736, 32), "station_zone": (18, 8), "day_of_week": (8, 8), "hour_of_day": (25, 8),
    }
    assert {name: tuple(layer.weight.shape) for name, layer in projection.categorical.items()} == expected_embeddings
    assert tuple(projection.node_type.weight.shape) == (2, 8)
    assert tuple(projection.elapsed_affine.weight.shape) == (8, 3)
    assert parameters(projection.categorical) + parameters(projection.node_type) == 300_408
    assert parameters(projection.elapsed_affine) == 32
    assert parameters(projection.projections) + parameters(projection.norms) == 42_368
    assert parameters(edge) == 1824 and parameters(projection) + parameters(edge) == 344_632
    assert len(model.layers) == 2 and parameters(model.layers) == 841_264
    assert parameters(model) == 1_185_896
    assert set(map(id, model.layers[0].parameters())).isdisjoint(map(id, model.layers[1].parameters()))
    for layer in model.layers:
        assert parameters(layer.queries) == 32_768
        assert parameters(layer.keys) == parameters(layer.values) == 98_304
        assert parameters(layer.edge_scores) == 768 and parameters(layer.relation_bias) == 24
        assert parameters(layer.edge_values) == 24_576
        assert parameters(layer.output) == 33_024 and parameters(layer.feedforward) == 131_840
        assert parameters(layer.attention_norm) + parameters(layer.feedforward_norm) == 1024
        for name in ("queries", "keys", "values", "edge_scores", "edge_values"):
            maps = getattr(layer, name)
            assert len(set(id(m.weight) for m in maps.values())) == len(maps)
            assert all(m.bias is None for m in maps.values())
        assert layer.attention_dropout.p == layer.feedforward_dropout.p == .1
    assert all(p.dtype == torch.float32 and p.device.type == "cpu" for p in model.parameters())


def test_projection_order_mask_and_trainable_unknown(model, sample):
    projector = model.input_representation
    model.train()
    packed = {}
    for kind in NODE_WIDTHS:
        projector.projections[kind].register_forward_pre_hook(
            lambda module, args, key=kind: packed.__setitem__(key, args[0].detach().clone()),
        )
        with torch.no_grad():
            projector.projections[kind].bias.fill_(1)
            projector.norms[kind].bias.fill_(2)
        sample.graph[kind].presence[-1] = False
    result = projector(sample)
    categories = {
        "train_node": ("train_service_category", "current_station_category"),
        "station_node": ("station_code", "station_zone", "day_of_week", "hour_of_day"),
    }
    for kind, width in (("train_node", 152), ("station_node", 173)):
        block = sample.graph[kind]
        assert block.x.shape == (block.num_nodes, NODE_WIDTHS[kind])
        assert packed[kind].shape == (block.num_nodes, width)
        assert result[kind].shape == (block.num_nodes, 128)
        torch.testing.assert_close(packed[kind][:, :NODE_WIDTHS[kind]], block.x)
        offset = NODE_WIDTHS[kind]
        for name in categories[kind]:
            embedding = projector.categorical[name]
            assert embedding.padding_idx is None and not embedding.weight[0].any()
            torch.testing.assert_close(packed[kind][:, offset:offset+embedding.embedding_dim],
                                       embedding(block[f"category_{name}"]))
            offset += embedding.embedding_dim
        types = projector.node_type.weight[projector.type_indices[kind]].expand(block.num_nodes, -1)
        elapsed = projector.elapsed_affine(torch.tensor([0., 1., 0.])).expand(block.num_nodes, -1)
        torch.testing.assert_close(packed[kind][:, offset:offset+8], types)
        torch.testing.assert_close(packed[kind][:, offset+8:], elapsed)
        affine = projector.projections[kind]
        norm = projector.norms[kind]
        expected = norm(F.gelu(F.linear(packed[kind], affine.weight, affine.bias))).masked_fill(
            ~block.presence.unsqueeze(-1), 0,
        )
        torch.testing.assert_close(result[kind], expected)
        assert not result[kind][-1].any() and torch.isfinite(result[kind]).all()
    sum(value[:, 0].sum() for value in result.values()).backward()
    for table in projector.categorical.values():
        assert table.weight.grad[0].abs().sum() > 0
        assert torch.isfinite(table.weight.grad).all()


def test_history_uses_snapshot_categories_and_shared_projection(adapter, model, sample):
    projector = model.input_representation.train()
    history = []
    for age, hour in ((120, 2), (60, 3)):
        raw = synthetic_snapshot(adapter.contract, minute=sample.identity.cutoff_minute-age)
        raw["station_node"]["categorical"]["hour_of_day"].fill(hour)
        raw["train_node"]["categorical"]["current_station_category"].fill(hour)
        history.append(adapter.convert(raw))
    kinds = {
        "train_node": ("train_service_category", "current_station_category"),
        "station_node": ("station_code", "station_zone", "day_of_week", "hour_of_day"),
    }
    calls = []
    projector.projections["station_node"].register_forward_hook(
        lambda module, args, result: calls.append(id(module.weight)),
    )
    current = projector(sample)
    issue = sample.identity.cutoff_minute
    historical = [projector.project_snapshot(snap, issue_minute=issue) for snap in history]
    station = history[0].graph["station_node"]
    phase = 2 * math.pi * 120 / 1440
    elapsed = projector.elapsed_affine(torch.tensor([math.sin(phase), math.cos(phase), math.log1p(120)/math.log(43201)]))
    joined = torch.cat((
        station.x[0], *(projector.categorical[k](station[f"category_{k}"][0]) for k in kinds["station_node"]),
        projector.node_type.weight[1], elapsed,
    ))
    want = projector.norms["station_node"](F.gelu(projector.projections["station_node"](joined)))
    torch.testing.assert_close(historical[0]["station_node"][0], want, atol=ATOL, rtol=RTOL)
    for kind, names in kinds.items():
        x = torch.stack([snap.graph[kind].x for snap in history])
        present = torch.stack([snap.graph[kind].presence for snap in history])
        categories = {k: torch.stack([snap.graph[kind][f"category_{k}"] for snap in history]) for k in names}
        offsets = torch.tensor([-120, -60])
        aligned = projector.project_history(kind, x, categories, present, offsets)
        torch.testing.assert_close(aligned, torch.stack([snap[kind] for snap in historical]), atol=ATOL, rtol=RTOL)
        assert torch.isfinite(aligned).all()
        assert projector.project_history(kind, x[:0], {k: v[:0] for k, v in categories.items()},
                                         present[:0], offsets[:0]).shape == (0, x.shape[1], 128)
        wrong = {k: sample.graph[kind][f"category_{k}"] for k in names}
        with pytest.raises(ValueError, match="index per input row"):
            projector.project_history(kind, x, wrong, present, offsets)
        with pytest.raises(ValueError, match="strictly before"):
            projector.project_history(kind, x, categories, present, torch.tensor([-60, 1]))
    assert set(calls) == {id(projector.projections["station_node"].weight)}
    # Issue-time categories can change without affecting any historical projection.
    sample.graph["station_node"].category_hour_of_day.fill_(5)
    assert not torch.allclose(projector(sample)["station_node"], current["station_node"])
    for original, snapshot in zip(historical, history, strict=True):
        compare_nodes(projector.project_snapshot(snapshot, issue_minute=issue), original)
    with pytest.raises(ValueError, match="strictly precede"):
        projector.project_snapshot(sample, issue_minute=issue)


def test_edge_encoding_preserves_row_alignment_and_metadata(model, sample):
    graph = sample.graph
    before = graph.clone()
    encoded = model.edge_encoder(graph)
    assert encoded.keys() == EDGE_WIDTHS.keys()
    for rel, width in EDGE_WIDTHS.items():
        store = graph[rel]
        weight = model.edge_encoder.projections[rel[1]]
        assert store.edge_index.dtype == torch.int64 and store.edge_attr.shape[1] == width
        expected = F.gelu(store.edge_attr @ weight.weight.T + weight.bias)
        torch.testing.assert_close(encoded[rel], expected)
        assert encoded[rel].shape == (store.num_edges, 32)
        for key in store.keys():
            torch.testing.assert_close(store[key], before[rel][key])
    scheduled = graph["train_node", "scheduled_to_visit", "station_node"]
    assert scheduled.edge_index.T.unique(dim=0).shape[0] < scheduled.num_edges
    assert scheduled.scheduled_visit_id.unique().numel() == scheduled.num_edges
    assert sorted(scheduled.category_station_step.tolist()) == [1, 2]
    sum(value.square().sum() for value in encoded.values()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.edge_encoder.parameters())


def independent_attention(layer, nodes, graph, edges):
    """Enumerate incoming instances and compute the accepted equations scalar-row-wise."""
    updates = {}
    weights = {rel: torch.zeros((graph[rel].num_edges, 4)) for rel in EDGE_WIDTHS}
    for kind, rows in nodes.items():
        result = torch.zeros_like(rows)
        for destination, node in enumerate(rows):
            if not graph[kind].presence[destination]:
                continue
            incoming = []
            for rel in EDGE_WIDTHS:
                source, name, target = rel
                if target != kind:
                    continue
                for index, (src, dst) in enumerate(graph[rel].edge_index.T.tolist()):
                    if dst != destination or not graph[source].presence[src]:
                        continue
                    edge = edges[rel][index]
                    q = (layer.queries[kind].weight @ node).reshape(4, 32)
                    k = (layer.keys[name].weight @ nodes[source][src]).reshape(4, 32)
                    v = (layer.values[name].weight @ nodes[source][src]).reshape(4, 32)
                    logit = (q * k).sum(dim=-1) / (32 ** .5) + layer.edge_scores[name].weight @ edge
                    logit = logit + layer.relation_bias[name]
                    message = v + (layer.edge_values[name].weight @ edge).reshape(4, 32)
                    incoming.append((rel, index, logit, message))
            if incoming:
                alpha = torch.stack([row[2] for row in incoming]).softmax(dim=0)
                message = sum(a[:, None] * row[3] for a, row in zip(alpha, incoming, strict=True))
                out = layer.output[kind]
                result[destination] = out.weight @ message.reshape(128) + out.bias
                for a, (rel, index, _, _) in zip(alpha, incoming, strict=True):
                    weights[rel][index] = a
        updates[kind] = result
    return updates, weights


def test_sparse_attention_matches_independent_multirelation_reference(model, sample):
    graph = sample.graph
    model.eval()
    with torch.no_grad():
        nodes, edges = model.input_representation(sample), model.edge_encoder(graph)
        for layer in model.layers:
            actual, weights = layer.attention_updates(nodes, graph, edges, return_weights=True)
            expected, alpha = independent_attention(layer, nodes, graph, edges)
            compare_nodes(actual, expected)
            for rel in EDGE_WIDTHS:
                torch.testing.assert_close(weights[rel], alpha[rel], atol=ATOL, rtol=RTOL)
            for kind, node in nodes.items():
                n = node.shape[0]
                g = torch.zeros((n, 4))
                counts = torch.zeros(n, dtype=torch.long)
                for rel in EDGE_WIDTHS:
                    if rel[2] == kind:
                        dst = graph[rel].edge_index[1]
                        g.index_add_(0, dst, weights[rel])
                        counts.index_add_(0, dst, torch.ones_like(dst))
                torch.testing.assert_close(g[counts > 0], torch.ones_like(g[counts > 0]))
                assert not actual[kind][counts == 0].any()
            rel = ("train_node", "scheduled_to_visit", "station_node")
            assert (weights[rel] > 0).all() and (weights[rel].sum(dim=0) < 1).all()
            nodes = layer(nodes, graph, edges)


def test_stable_softmax_extreme_finite_logits_and_masking():
    logits = torch.tensor([[1e4, -1e5], [1e4 - 2, -1e5 + 3], [8., -8.], [1e6, 1e6]], requires_grad=True)
    destination = torch.tensor([0, 0, 2, 2])
    eligible = torch.tensor([True, True, False, False])
    alpha, has = segment_softmax(logits, destination, 4, eligible)
    assert has.tolist() == [True, False, False, False]
    torch.testing.assert_close(alpha[:2], logits[:2].softmax(0))
    assert not alpha[2:].any()
    alpha[0].sum().backward()
    assert torch.isfinite(logits.grad).all() and not logits.grad[2:].any()


def test_edge_scores_and_messages_contribute_independently(model, sample):
    graph = sample.graph
    layer = model.layers[0]
    name = "scheduled_to_visit"
    rel = ("train_node", name, "station_node")
    with torch.no_grad():
        nodes, edges = model.input_representation(sample), model.edge_encoder(graph)
        layer.edge_scores[name].weight.fill_(.25)
        layer.edge_values[name].weight.fill_(.25)
        update, alpha = layer.attention_updates(nodes, graph, edges, return_weights=True)
        layer.edge_values[name].weight.zero_()
        alternate, beta = layer.attention_updates(nodes, graph, edges, return_weights=True)
        assert (update["station_node"] - alternate["station_node"]).abs().max() > 1e-4
        for key in EDGE_WIDTHS:
            torch.testing.assert_close(alpha[key], beta[key])
        layer.edge_scores[name].weight.zero_()
        _, without_scores = layer.attention_updates(nodes, graph, edges, return_weights=True)
        assert not torch.allclose(alpha[rel], without_scores[rel])


@pytest.mark.parametrize("train,station", [((), (1, 2)), ((9,), ()), ((), ()), ((7,), (1, 2))])
def test_empty_relations_and_isolated_nodes_keep_residual_and_ffn(adapter, model, train, station):
    raw = synthetic_snapshot(adapter.contract, train_ids=train, station_ids=station)
    for block in raw["relations"].values():
        block["edge_index"] = block["edge_index"][:, :0]
        block["edge_attr"] = block["edge_attr"][:0]
        block["audit"]["scheduled_visit_id"] = block["audit"]["scheduled_visit_id"][:0]
        for sidecar in ("categorical", "validity"):
            block[sidecar] = {key: values[:0] for key, values in block[sidecar].items()}
    graph = adapter.convert(raw).graph
    model.eval()
    with torch.no_grad():
        nodes, edges = model.input_representation(graph), model.edge_encoder(graph)
        for rel in EDGE_WIDTHS:
            assert edges[rel].shape == (0, 32)
        for layer in model.layers:
            for projection in layer.output.values():
                projection.bias.fill_(2)
            updates, diagnostics = layer.attention_updates(nodes, graph, edges, return_weights=True)
            assert all(not value.any() for value in updates.values())
            assert all(value.shape == (0, 4) for value in diagnostics.values())
            expected = {}
            for kind in NODE_WIDTHS:
                residual = layer.attention_norm[kind](nodes[kind])
                expected[kind] = layer.feedforward_norm[kind](residual + layer.feedforward[kind](residual))
            nodes = layer(nodes, graph, edges)
            compare_nodes(nodes, expected)
        assert nodes["train_node"].shape == (len(train), 128)
        assert nodes["station_node"].shape == (len(station), 128)


def test_incident_edges_of_absent_rows_are_ineligible(model, sample):
    model.eval()
    graph = sample.graph
    graph["train_node"].presence[0] = False
    with torch.no_grad():
        nodes = model.input_representation(sample)
        edges = model.edge_encoder(graph)
        _, weights = model.layers[0].attention_updates(nodes, graph, edges, return_weights=True)
        for rel in EDGE_WIDTHS:
            src, dst = graph[rel].edge_index
            valid = graph[rel[0]].presence[src] & graph[rel[2]].presence[dst]
            assert not weights[rel][~valid].any()
        assert not model(sample)["train_node"][0].any()


@pytest.mark.parametrize("nodes,edges", [(True, False), (False, True), (True, True)])
def test_node_and_edge_permutation_equivariance(model, sample, nodes, edges):
    model.eval()
    graph = sample.graph
    permuted = graph.clone()
    order = {kind: torch.arange(graph[kind].num_nodes) for kind in NODE_WIDTHS}
    if nodes:
        order = {kind: index.flip(0) for kind, index in order.items()}
    inverse = {kind: p.argsort() for kind, p in order.items()}
    for kind, permutation in order.items():
        for key, value in graph[kind].items():
            if isinstance(value, torch.Tensor):
                permuted[kind][key] = value[permutation]
    for rel in EDGE_WIDTHS:
        original = graph[rel]
        permutation = torch.arange(original.num_edges)
        if edges:
            permutation = permutation.flip(0)
        for key, value in original.items():
            if key != "edge_index":
                permuted[rel][key] = value[permutation]
        src, dst = original.edge_index[:, permutation]
        permuted[rel].edge_index = torch.stack((inverse[rel[0]][src], inverse[rel[2]][dst]))
    with torch.no_grad():
        original = model(graph)
        compare_nodes(model(permuted), {k: v[order[k]] for k, v in original.items()})
        for kind in NODE_WIDTHS:
            torch.testing.assert_close(permuted[kind].global_index, graph[kind].global_index[order[kind]])


def test_independent_batch_equivalence_and_isolation(adapter, model, sample):
    other = adapter.convert(synthetic_snapshot(adapter.contract, train_ids=(7,), station_ids=(1, 4)))
    batch = batch_samples((GraphSample(sample), GraphSample(other))).to("cpu")
    graph = batch.graph
    assert batch.identities == (sample.identity, other.identity)
    model.eval()
    with torch.no_grad():
        left, right = model(sample), model(other)
        compare_nodes(model(graph), {k: torch.cat((left[k], right[k])) for k in NODE_WIDTHS})
        for rel in EDGE_WIDTHS:
            a, b = graph[rel].edge_index
            assert torch.equal(graph[rel[0]].batch[a], graph[rel[2]].batch[b])
        for kind in NODE_WIDTHS:
            cut = graph[kind].ptr[1]
            assert torch.equal(graph[kind].global_index,
                               torch.cat((sample.graph[kind].global_index, other.graph[kind].global_index)))
            graph[kind].x[cut:] += 100
        compare_nodes({kind: node[:len(left[kind])] for kind, node in model(graph).items()}, left)


def test_supervision_and_realized_membership_are_outside_encoder(model, sample, monkeypatch):
    from src.learning.data.supervision_adapter import SupervisionAdapter

    def fail(*args, **kwargs):
        pytest.fail("The spatial encoder accessed supervision")

    monkeypatch.setattr(SupervisionAdapter, "issue", fail)
    monkeypatch.setattr(SupervisionAdapter, "retrieve", fail)
    model.eval()
    with torch.no_grad():
        before = model(sample)
        for kind in NODE_WIDTHS:
            store = sample.graph[kind]
            store.realized_future_membership = torch.arange(store.num_nodes)
            store.future_target = torch.full((store.num_nodes,), float("nan"))
        for rel in EDGE_WIDTHS:
            sample.graph[rel].realized_future_membership = torch.full((sample.graph[rel].num_edges,), -1)
        compare_nodes(model(sample), before)


def test_full_encoder_backward_state_roundtrip_and_eval_determinism(model, sample, tmp_path):
    model.train()
    outputs = model(sample.to("cpu"))
    for kind, value in outputs.items():
        assert value.shape == (sample.graph[kind].num_nodes, 128)
        assert torch.isfinite(value).all()
    sum(x[:, :5].square().mean() for x in outputs.values()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(layer.queries["station_node"].weight.grad.abs().sum() > 0 for layer in model.layers)
    path = tmp_path / "spatial-test-state.pt"
    torch.save(model.state_dict(), path)
    restored = SpatialEncoder.from_release(ROOT)
    restored.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model.eval()
    restored.eval()
    with torch.no_grad():
        expected = model(sample)
        for kind, result in model(sample).items():
            assert torch.equal(result, expected[kind])
        compare_nodes(restored(sample), expected)
