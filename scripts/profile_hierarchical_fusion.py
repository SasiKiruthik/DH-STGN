"""Profile the Task 11 hierarchy and integrated encoder on bounded frozen CPU graphs."""

import argparse
import gc
import json
from pathlib import Path
import platform
import sys

import torch
import torch_geometric
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.profile_spatial_encoder import ATOL, RTOL, MINIMUM_AVAILABLE_BYTES, MemoryGuard, available_memory
from scripts.profile_spatial_temporal_fusion import CASES, BATCH_MINUTES, gradient_evidence, load_sample, output_shapes, profile_backward
from scripts.validate_learning_environment import GRAPH_DIRECTORY, graph_evidence, measure, memory_status
from src.data_preparation.preprocessing import process_peak_rss
from src.graph_construction.graph_loader import GraphLoader
from src.learning.data.batching import GraphSample, batch_samples
from src.learning.data.device_utils import cpu_profile
from src.learning.data.tensor_adapter import TensorAdapter
from src.learning.models.hierarchical_fusion import HIERARCHICAL_RELATIONS, SCHEDULED, HierarchicalEncoder
from src.learning.models.temporal_history import HistoryPreparer
from src.validation.release import check


def parallel_visits(graph):
    samples = {}
    for rel in sorted(SCHEDULED):
        store = graph[rel]
        _, inverse, counts = torch.unique(store.edge_index, dim=1, return_inverse=True, return_counts=True)
        groups = {}
        for row in torch.where(counts[inverse] > 1)[0].tolist():
            index = tuple(store.edge_index[:, row].tolist())
            groups.setdefault(index, []).append(int(store.scheduled_visit_id[row]))
        samples[rel[1]] = [{"source_global_id": int(graph[rel[0]].global_index[src]),
                            "destination_global_id": int(graph[rel[2]].global_index[dst]),
                            "scheduled_visit_ids_in_edge_order": visits}
                           for (src, dst), visits in groups.items()]
    return samples


def direction_evidence(model, inputs, fused, outputs, diagnostics):
    details = {}
    for name, info in diagnostics.items():
        direction = getattr(model.hierarchy, name)
        source, kind = direction.source_kind, direction.target_kind
        presence = inputs.graph[kind].presence
        covered = info.coverage
        fallback = presence & ~covered
        check(torch.equal(outputs[kind][fallback], fused[kind][fallback]), f"{name} exact identity fallback differs")
        check(not bool(outputs[kind][~presence].any()), f"{name} absent row produced output")
        torch.testing.assert_close(info.attention_sums, covered.to(info.attention_sums), atol=ATOL, rtol=RTOL)
        count = int(covered.sum())
        eligible = sum(info.eligible_edges.values())
        graph = inputs.graph
        for rel in direction.relations:
            src, dst = graph[rel].edge_index
            edge_mask = graph[source].presence[src] & graph[kind].presence[dst]
            check(info.attention_weights[rel].shape == src.shape and not bool(info.attention_weights[rel][~edge_mask].any()),
                  f"{rel[1]} attention rows differ")
            if info.eligible_edges[rel]:
                check(info.eligible_edges[rel] == int(edge_mask.sum()), f"{rel[1]} eligible edge count differs")
        details[name] = {
            "destination_rows": graph[kind].num_nodes, "covered_destinations": count,
            "exact_fallback_rows": int(fallback.sum()),
            "max_attention_normalization_error": float((info.attention_sums[covered] - 1).abs().max()) if count else 0.,
            "incoming_count_sum": int(info.incoming_counts.sum()),
            "maximum_incoming_count": int(info.incoming_counts.max()) if len(info.incoming_counts) else 0,
            "eligible_edges": {rel[1]: n for rel, n in info.eligible_edges.items()},
            "projected_value_rows": {rel[1]: n for rel, n in info.projected_value_rows.items()},
            "mean_relation_attention_per_covered_destination": {
                rel[1]: float(weights[covered].mean()) if count else None
                for rel, weights in info.attention_by_relation.items()
            },
            "gate_mean": float(info.gate.mean) if count else None,
            "gate_low_fraction": float(info.gate.low_fraction) if count else None,
            "gate_high_fraction": float(info.gate.high_fraction) if count else None,
        }
        if eligible:
            width, attention, edge_dim = model.hierarchy.hidden, direction.scorer.in_features, model.hierarchy.edge_dim
            details[name]["estimated_macs"] = {
                "directional_node_projections": (len(fused[source]) + len(fused[kind])) * width * attention,
                "edge_projections_and_scoring": eligible * attention * (edge_dim + 1),
                "value_projections": sum(info.projected_value_rows.values()) * width * width,
                "weighted_value_accumulation": eligible * width,
                "adaptive_gate": count * 2 * width * width,
            }
        else:
            details[name]["estimated_macs"] = {}
    return details


def profile_forward(model, inputs, history, repeats):
    spatial = model.spatial_temporal.spatial
    edge_calls, current_calls, layer_edges = [], [], []
    handles = [spatial.edge_encoder.register_forward_hook(lambda _, args, value: edge_calls.append(value)),
               spatial.input_representation.register_forward_hook(lambda *args: current_calls.append(True))]
    handles += [layer.register_forward_pre_hook(lambda _, args: layer_edges.append(args[2]))
                for layer in spatial.layers]
    try:
        with torch.no_grad():
            fused, encoded = model.encode(inputs, history)
    finally:
        for handle in handles:
            handle.remove()
    check(len(edge_calls) == len(current_calls) == 1 and all(value is encoded for value in layer_edges)
          and encoded is edge_calls[0], "Integrated edge or current-input projection was not shared")
    with torch.inference_mode():
        outputs, stats = model.hierarchy(fused, inputs, encoded, diagnostics=True)
        shapes = output_shapes(inputs, outputs)
        directions = direction_evidence(model, inputs, fused, outputs, stats)
        integrated = model(inputs, history)
        for kind in outputs:
            torch.testing.assert_close(integrated[kind], outputs[kind], atol=ATOL, rtol=RTOL)
        del integrated, outputs, stats
        isolated_inference = measure(lambda: model.hierarchy(fused, inputs, encoded), repeats)
        integrated_inference = measure(lambda: model(inputs, history), repeats)

    node_leaves = {kind: rows.detach().requires_grad_() for kind, rows in fused.items()}
    edge_leaves = {rel: encoded[rel].detach().requires_grad_() for rel in HIERARCHICAL_RELATIONS}

    def clear():
        model.hierarchy.zero_grad(set_to_none=True)
        for rows in (*node_leaves.values(), *edge_leaves.values()):
            rows.grad = None

    def validate(values):
        output_shapes(inputs, values)
        return {"node_features": {kind: gradient_evidence([rows]) for kind, rows in node_leaves.items()},
                "encoded_edges": {rel[1]: gradient_evidence([rows]) for rel, rows in edge_leaves.items()},
                "bottom_up": gradient_evidence(list(model.hierarchy.bottom_up.parameters())),
                "top_down": gradient_evidence(list(model.hierarchy.top_down.parameters()))}

    isolated_backward = profile_backward(lambda: model.hierarchy(node_leaves, inputs, edge_leaves),
                                         clear, validate, repeats)
    return {"output_shapes": shapes, "directions": directions, "edge_encoding_calls": 1,
            "current_input_projection_calls": 1,
            "hierarchical_macs": sum(sum(row["estimated_macs"].values()) for row in directions.values()),
            "hierarchy_inference": isolated_inference, "hierarchy_autograd": isolated_backward,
            "integrated_inference": integrated_inference}


def profile_integrated_backward(model, inputs, history, repeats):
    spatial_temporal = model.spatial_temporal
    spatial = spatial_temporal.spatial

    def validate(outputs):
        output_shapes(inputs, outputs)
        modules = {"shared_input": spatial.input_representation, "shared_edge_encoder": spatial.edge_encoder,
                   "spatial_layers": spatial.layers, "temporal": spatial_temporal.temporal,
                   "spatial_temporal_fusion": spatial_temporal.fusion,
                   "bottom_up": model.hierarchy.bottom_up, "top_down": model.hierarchy.top_down}
        evidence = {name: gradient_evidence(list(module.parameters())) for name, module in modules.items()}
        for name in ("shared_input", "shared_edge_encoder", "spatial_layers", "spatial_temporal_fusion"):
            check(evidence[name]["nonzero_tensors"] > 0, f"Missing upstream gradient in {name}")
        for name in ("bottom_up", "top_down"):
            available = any(inputs.graph[rel].num_edges for rel in modules[name].relations)
            check(bool(evidence[name]["nonzero_tensors"]) == available, f"{name} gradient coverage differs")
        if inputs.graph["train_node"].num_nodes:
            check(evidence["temporal"]["nonzero_tensors"] > 0, "Missing upstream temporal gradients")
        return evidence

    return profile_backward(lambda: model(inputs, history), lambda: model.zero_grad(set_to_none=True), validate, repeats)


def profile_batch(model, inputs, histories, repeats):
    batch = batch_samples(map(GraphSample, inputs))
    with torch.inference_mode():
        separate = [model(sample, history) for sample, history in zip(inputs, histories, strict=True)]
        values = model(batch, histories)
        for kind in values:
            torch.testing.assert_close(values[kind], torch.cat([rows[kind] for rows in separate]), atol=ATOL, rtol=RTOL)
        shapes = output_shapes(batch, values)
        timing = measure(lambda: model(batch, histories), repeats)
    return {"output_shapes": shapes, "integrated_inference": timing, "isolation": "matched_separate_inference"}


def profile(args, result):
    result["environment"]["available_bytes_at_initialization"] = available_memory("hierarchy profiler initialization")
    config = cpu_profile(ROOT)
    check(config["device"] == "cpu" and config["dtype"] == "float32"
          and config["torch_num_threads"] == 4 and config["dataloader_num_workers"] == 0,
          "The accepted CPU profile differs")
    torch.set_num_threads(config["torch_num_threads"])
    torch.manual_seed(2026)
    design = yaml.safe_load((ROOT / "configs/model_design.yaml").read_text(encoding="utf-8"))
    label = "two-graph hierarchy batch" if args.batch else f"hierarchy cutoff minute {args.cutoff} ({args.phase})"
    result["available_bytes_before_graph_load"] = available_memory(label)
    loader = GraphLoader(GRAPH_DIRECTORY, ROOT)
    adapter = TensorAdapter.from_loader(loader)
    prepare = HistoryPreparer(loader, adapter.contract, design)
    minutes = BATCH_MINUTES if args.batch else (args.cutoff,)
    samples = [load_sample(loader, adapter, prepare, minute) for minute in minutes]
    inputs, histories = zip(*samples, strict=True)
    model = HierarchicalEncoder(adapter.contract, design).eval()
    parameters = [p for _, p in model.named_parameters(remove_duplicate=False) if p.requires_grad]
    check(len({id(p) for p in parameters}) == len(parameters) and sum(p.numel() for p in parameters) == 2084976,
          "Integrated parameter count or shared registration differs")
    loader._station_cache.cache_clear()
    del loader, adapter, prepare
    gc.collect()
    result["available_bytes_before_model_execution"] = memory_status()[1]
    result["graphs"] = [graph_evidence(sample) | {
        "parallel_scheduled_visits": parallel_visits(sample.graph),
        "history_offsets": {name: offsets.tolist() for name, offsets in history.offsets.items()},
    } for sample, history in samples]
    if args.cutoff == 11880:
        check(all(result["graphs"][0]["parallel_scheduled_visits"].values()),
              "Reference parallel visits are missing in one or both directions")
    if args.batch:
        result.update(profile_batch(model, inputs, histories, args.repeats))
    elif args.phase == "backward":
        result["integrated_autograd"] = profile_integrated_backward(model, inputs[0], histories[0], args.repeats)
    else:
        result.update(profile_forward(model, inputs[0], histories[0], args.repeats))
    result["status"] = "passed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = parser.add_mutually_exclusive_group(required=True)
    cases.add_argument("--cutoff", type=int, choices=CASES)
    cases.add_argument("--batch", action="store_true")
    parser.add_argument("--phase", choices=("forward", "backward"), default="forward")
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch and args.phase != "forward":
        parser.error("The independent graph batch profiles inference")
    result = {"cutoff_minutes": list(BATCH_MINUTES if args.batch else (args.cutoff,)),
              "phase": "batch" if args.batch else args.phase,
              "environment": {"device": "cpu", "dtype": "float32", "python": platform.python_version(),
                              "pytorch": torch.__version__, "pyg": torch_geometric.__version__,
                              "torch_threads": 4, "loader_workers": 0,
                              "guard_minimum_available_bytes": MINIMUM_AVAILABLE_BYTES}}
    try:
        profile(args, result)
    except MemoryGuard as error:
        result.update(status="blocked_by_memory_guard", blocked_condition=str(error))
    result["process_peak_working_set_bytes"] = process_peak_rss()
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{result['phase']} {result['cutoff_minutes']}: {result.get('blocked_condition', 'passed')}")
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    sys.exit(main())
