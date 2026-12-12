"""Profile the production spatial encoder on a small, fixed set of frozen CPU graphs."""

import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import torch
import torch_geometric
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_learning_environment import (
    GRAPH_DIRECTORY, graph_evidence, measure, memory_status, reconcile_graph, statistics,
)
from src.data_preparation.preprocessing import process_peak_rss
from src.graph_construction.graph_loader import GraphLoader
from src.learning.data.batching import GraphSample, batch_samples
from src.learning.data.device_utils import cpu_profile
from src.learning.data.input_validation import EDGE_WIDTHS, NODE_WIDTHS
from src.learning.data.tensor_adapter import TensorAdapter
from src.learning.models.spatial_encoder import SpatialEncoder
from src.validation.release import check


CASES = (
    (0, "hourly_joint"),
    (6, "event_driven"),
    (11580, "hourly_joint"),
    # This training hour lies inside a frozen state with two future visits to the same station.
    (11880, "hourly_joint"),
    (14821, "event_driven"),
)
MINIMUM_AVAILABLE_BYTES = 2 * 1024**3
ATOL, RTOL = 3e-6, 3e-5


class MemoryGuard(RuntimeError):
    """Insufficient available RAM for a guarded real-graph operation."""


def available_memory(stage):
    _, available = memory_status()
    if available is not None and available < MINIMUM_AVAILABLE_BYTES:
        raise MemoryGuard(f"{stage} requires 2 GiB available RAM, found {available} bytes")
    return available


def inventory(model):
    inp = model.input_representation
    result = {
        "categorical_tables": {key: table.weight.numel() for key, table in inp.categorical.items()},
        "node_type_embedding": inp.node_type.weight.numel(),
        "elapsed_affine": sum(p.numel() for p in inp.elapsed_affine.parameters()),
        "node_projections_and_norms": sum(p.numel() for p in inp.projections.parameters())
        + sum(p.numel() for p in inp.norms.parameters()),
        "edge_encoders": {key: sum(p.numel() for p in layer.parameters())
                          for key, layer in model.edge_encoder.projections.items()},
        "shgt_per_layer": [{
            key: sum(p.numel() for p in getattr(layer, key).parameters())
            for key in (
                "queries", "keys", "values", "edge_scores", "edge_values", "relation_bias", "output",
                "attention_norm", "feedforward_norm", "feedforward",
            )
        } for layer in model.layers],
    }
    result["input_and_edge_total"] = (
        sum(result["categorical_tables"].values()) + result["node_type_embedding"] + result["elapsed_affine"]
        + result["node_projections_and_norms"] + sum(result["edge_encoders"].values())
    )
    result["shgt_total"] = sum(sum(layer.values()) for layer in result["shgt_per_layer"])
    result["trainable_total"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    check((result["input_and_edge_total"], result["shgt_total"], result["trainable_total"]) ==
          (344632, 841264, 1185896), "Parameter inventory differs from Task 7")
    return result


def estimate(design, graph):
    """Count affine and attention MACs and representative tensor sizes, excluding workspaces."""
    counts = {kind: graph[kind].num_nodes for kind in NODE_WIDTHS}
    n = sum(counts.values())
    active = {rel: graph[rel].num_edges for rel in EDGE_WIDTHS if graph[rel].num_edges}
    e = sum(active.values())
    d = design["hidden_dim"]
    g = design["input"]["edge_dim"]
    k, f = design["shgt"]["heads"], design["shgt"]["feedforward_dim"]
    num_destinations = sum(counts[kind] for kind in {rel[2] for rel in active})
    macs = {
        "current_node_projections": 24 + sum(counts[kind] * width * d
                                             for kind, width in design["input"]["projection_widths"].items()),
        "edge_encoding": sum(count * EDGE_WIDTHS[rel] * g for rel, count in active.items()),
        "per_layer": {
            "queries": num_destinations * d**2,
            "keys_and_values": 2 * sum(counts[rel[0]] for rel in active) * d**2,
            "scores": e * (d + g*k),
            "edge_messages": e * g*d,
            "weighted_aggregation": e * d,
            "output": n * d**2,
            "feedforward": 2 * n * d*f,
        },
    }
    macs["all_layers_and_inputs"] = (macs["current_node_projections"] + macs["edge_encoding"]
                                    + design["shgt"]["layers"] * sum(macs["per_layer"].values()))
    bytes_estimate = {
        "input_graph_tensor_payload": sum(t.numel() * t.element_size() for store in graph.stores
                                          for t in store.values() if torch.is_tensor(t)),
        "current_node_latents": n * d * 4,
        "encoded_edge_rows": e * g * 4,
        "one_edge_score_array": e * k * 4,
        "one_edge_message_array": e * d * 4,
        "one_feedforward_hidden_array": n * f * 4,
    }
    return {"forward_macs": macs, "tensor_bytes": bytes_estimate}


def forward_backward(model, inputs, repeats):
    model.train()
    forward, backward = [], []
    diagnostics = {}
    for _ in range(repeats):
        model.zero_grad(set_to_none=True)
        start = perf_counter()
        output = model(inputs)
        forward.append((perf_counter() - start) * 1000)
        loss = sum(value[:, :8].square().mean() for value in output.values() if value.numel())
        check(bool(torch.isfinite(loss)), "Nonfinite diagnostic objective")
        start = perf_counter()
        loss.backward()
        backward.append((perf_counter() - start) * 1000)
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        check(bool(grads) and all(torch.isfinite(g).all() for g in grads)
              and any(torch.count_nonzero(g) for g in grads), "Nonfinite or absent diagnostic gradients")
        diagnostics = {"finite_gradients": True, "gradient_tensors": len(grads),
                       "parameter_tensors": len(list(model.parameters()))}
        del loss, output, grads
    model.zero_grad(set_to_none=True)
    model.eval()
    return {"autograd_forward": statistics(forward), "backward_only": statistics(backward)}, diagnostics


def profile_graph(model, loader, adapter, design, minute, mode, repeats):
    available = available_memory(f"{mode} graph at minute {minute}")
    start = perf_counter()
    raw = loader.get_graph_snapshot(minute, mode)
    first_snapshot = (perf_counter() - start) * 1000
    inputs = adapter.convert(raw)
    reconcile_graph(adapter, raw, inputs)
    graph = inputs.graph
    timings = {
        "first_snapshot_load": statistics([first_snapshot]),
        "warm_snapshot_load": measure(lambda: loader.get_graph_snapshot(minute, mode), repeats),
        "graph_conversion": measure(lambda: adapter.convert(raw), repeats),
    }
    row_info = graph_evidence(inputs)
    check(set(graph.edge_types) == EDGE_WIDTHS.keys(), "Frozen snapshot does not expose all six relation stores")
    estimate_info = estimate(design, graph)
    if minute == 11880:
        scheduled = graph["train_node", "scheduled_to_visit", "station_node"]
        check(row_info["parallel_scheduled_edges_beyond_first"] > 0, "Expected a real parallel scheduled pair")
        pairs = scheduled.edge_index.T
        _, inverse, counts = pairs.unique(dim=0, return_inverse=True, return_counts=True)
        mask = counts[inverse] > 1
        check(scheduled.scheduled_visit_id[mask].unique().numel() == int(mask.sum()),
              "Real parallel edges must retain separate scheduled visit IDs")
        row_info["parallel_scheduled_visit_ids"] = scheduled.scheduled_visit_id[mask].tolist()
    del raw

    model.eval()
    with torch.inference_mode():
        nodes = model.input_representation(inputs)
        edge_rows = model.edge_encoder(graph)
        first = model.layers[0](nodes, graph, edge_rows)
        output = model(inputs)
        expected = {kind: (graph[kind].num_nodes, design["hidden_dim"]) for kind in NODE_WIDTHS}
        check(all(output[kind].shape == expected[kind] and torch.isfinite(output[kind]).all() for kind in NODE_WIDTHS),
              "Unexpected spatial output")
        repeats_output = model(inputs)
        check(all(torch.equal(repeats_output[kind], output[kind]) for kind in NODE_WIDTHS),
              "Real inference is not deterministic on repeated CPU execution")
        timings.update({
            "input_projection": measure(lambda: model.input_representation(inputs), repeats),
            "edge_encoding": measure(lambda: model.edge_encoder(graph), repeats),
            "shgt_layer_1": measure(lambda: model.layers[0](nodes, graph, edge_rows), repeats),
            "shgt_layer_2": measure(lambda: model.layers[1](first, graph, edge_rows), repeats),
            "inference_forward": measure(lambda: model(inputs), repeats),
        })
        del nodes, edge_rows, first, output, repeats_output

    gradient_timings, check_results = forward_backward(model, inputs, repeats)
    return row_info | estimate_info | check_results | {
        "finite_ordered_outputs": True, "output_shapes": {kind: list(shape) for kind, shape in expected.items()},
        "available_memory_at_start_bytes": available, "timings": timings | gradient_timings,
        "process_peak_rss_so_far_bytes": process_peak_rss(),
    }


def profile_batch(model, loader, adapter, repeats):
    try:
        available = available_memory("two-graph independent batch")
    except MemoryGuard as error:
        return {"status": "blocked_by_memory_guard", "condition": str(error)}
    left = adapter.convert(loader.get_graph_snapshot(6, "event_driven"))
    right = adapter.convert(loader.get_graph_snapshot(11880, "hourly_joint"))
    batch = batch_samples((GraphSample(left), GraphSample(right)))
    graph = batch.graph
    model.eval()
    with torch.inference_mode():
        separate = model(left), model(right)
        outputs = model(graph)
        for kind in NODE_WIDTHS:
            torch.testing.assert_close(outputs[kind], torch.cat([row[kind] for row in separate]), atol=ATOL, rtol=RTOL)
        for rel in EDGE_WIDTHS:
            src, dst = graph[rel].edge_index
            check(torch.equal(graph[rel[0]].batch[src], graph[rel[2]].batch[dst]), "Batch contains crossed edge indices")
        timing = measure(lambda: model(graph), repeats)
    return {"status": "passed", "available_memory_at_start_bytes": available,
            "cutoff_minutes": [left.identity.cutoff_minute, right.identity.cutoff_minute],
            "output_shapes": {kind: list(outputs[kind].shape) for kind in NODE_WIDTHS},
            "edge_counts": {rel[1]: graph[rel].num_edges for rel in EDGE_WIDTHS}, "inference_forward": timing}


def profile(repeats, cases, include_batch):
    config = cpu_profile(ROOT)
    check(config["device"] == "cpu" and config["dtype"] == "float32" and config["torch_num_threads"] == 4
          and config["dataloader_num_workers"] == 0, "The accepted local CPU resource profile differs")
    torch.set_num_threads(config["torch_num_threads"])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2026)
        return _profile(config, repeats, cases, include_batch)


def _profile(config, repeats, cases, include_batch):
    design = yaml.safe_load((ROOT / "configs/model_design.yaml").read_text(encoding="utf-8"))
    total, available = memory_status()
    result = {
        "python": platform.python_version(), "pytorch": torch.__version__, "pyg": torch_geometric.__version__,
        "device": "cpu", "dtype": config["dtype"], "torch_threads": torch.get_num_threads(),
        "dataloader_workers": config["dataloader_num_workers"], "physical_memory_bytes": total,
        "initially_available_memory_bytes": available, "guard_minimum_available_bytes": MINIMUM_AVAILABLE_BYTES,
        "selected_cases": [{"cutoff_minute": minute, "family": mode} for minute, mode in cases], "graphs": [],
    }
    start = perf_counter()
    model = SpatialEncoder.from_release(ROOT)
    result["cold_model_construction"] = statistics([(perf_counter() - start) * 1000])
    result["parameters"] = inventory(model)
    try:
        available_memory("frozen graph loader")
        start = perf_counter()
        loader = GraphLoader(GRAPH_DIRECTORY, ROOT)
        result["cold_loader_initialization"] = statistics([(perf_counter() - start) * 1000])
        adapter = TensorAdapter.from_loader(loader)
        for minute, mode in cases:
            result["graphs"].append(profile_graph(model, loader, adapter, design, minute, mode, repeats))
        if include_batch:
            result["independent_batch"] = profile_batch(model, loader, adapter, repeats)
        result["real_graph_status"] = "passed"
    except MemoryGuard as error:
        result["real_graph_status"] = "blocked_by_memory_guard"
        result["blocked_condition"] = str(error)
    result["process_peak_rss_bytes"] = process_peak_rss()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5, choices=range(3, 8))
    parser.add_argument("--output", type=Path, help="Write machine-readable profile evidence")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--cutoff", type=int, choices=[minute for minute, _ in CASES],
                       help="Profile just one fixed cutoff in a fresh process")
    scope.add_argument("--batch-only", action="store_true", help="Check just the fixed independent two-graph batch")
    args = parser.parse_args()
    cases = () if args.batch_only else tuple(case for case in CASES if args.cutoff is None or case[0] == args.cutoff)
    result = profile(args.repeats, cases, args.cutoff is None)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Trainable parameter count: {result['parameters']['trainable_total']:,}")
    if "blocked_condition" in result:
        print(result["blocked_condition"])
        return 2
    print(f"PASS {len(result['graphs'])} frozen graphs, peak RSS {result['process_peak_rss_bytes'] / 1024**2:.1f} MiB")
    if "independent_batch" in result:
        print("Independent batch", result["independent_batch"]["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
