"""Profile Task 10 on bounded frozen CPU graphs, one invocation per phase and graph."""

import argparse
import gc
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

from scripts.profile_spatial_encoder import ATOL, RTOL, MINIMUM_AVAILABLE_BYTES, MemoryGuard, available_memory
from scripts.validate_learning_environment import GRAPH_DIRECTORY, graph_evidence, measure, memory_status, reconcile_graph, statistics
from src.data_preparation.preprocessing import process_peak_rss
from src.graph_construction.graph_loader import GraphLoader
from src.learning.data.batching import GraphSample, batch_samples
from src.learning.data.device_utils import cpu_profile
from src.learning.data.tensor_adapter import TensorAdapter
from src.learning.models.spatial_temporal_fusion import SpatialTemporalEncoder
from src.learning.models.temporal_history import BRANCHES, HistoryPreparer
from src.validation.release import check


CASES = {0: "hourly_joint", 26: "event_driven", 11580: "hourly_joint", 11880: "hourly_joint"}
BATCH_MINUTES = (0, 26)


def timed(call):
    start = perf_counter()
    result = call()
    return result, (perf_counter() - start) * 1000


def load_sample(loader, adapter, prepare, minute):
    raw = loader.get_graph_snapshot(minute, CASES[minute])
    inputs = adapter.convert(raw)
    reconcile_graph(adapter, raw, inputs)
    del raw
    history = prepare.prepare(inputs)
    for kind, ids in history.global_ids.items():
        check(ids == tuple(inputs.identity.global_to_local[kind])
              and ids == tuple(inputs.graph[kind].global_index.tolist()), f"{kind} current node identity differs")
    return inputs, history


def output_shapes(inputs, values):
    shapes = {kind: [inputs.graph[kind].num_nodes, 128] for kind in inputs.graph.node_types}
    check(set(values) == set(shapes) and all(list(output.shape) == shapes[kind] and torch.isfinite(output).all()
                                            for kind, output in values.items()), "Invalid fused output shape or values")
    return shapes


def diagnostic_objective(outputs):
    """Use only eight feature channels and no labels or supervision."""
    return sum(value[:, :8].square().sum() / max(1, len(value)) for value in outputs.values())


def gradient_evidence(parameters):
    gradients = [parameter.grad for parameter in parameters]
    exercised = [gradient for gradient in gradients if gradient is not None]
    check(all(torch.isfinite(gradient).all() for gradient in exercised), "Nonfinite diagnostic gradient")
    return {"parameter_tensors": len(gradients), "exercised_tensors": len(exercised),
            "nonzero_tensors": sum(bool(gradient.count_nonzero()) for gradient in exercised)}


def profile_backward(call, clear, validate, repeats):
    forward_ms, backward_ms = [], []
    for step in range(repeats + 1):
        clear()
        values, elapsed_forward = timed(call)
        loss = diagnostic_objective(values)
        check(bool(torch.isfinite(loss)), "Diagnostic loss is not finite")
        _, elapsed_backward = timed(loss.backward)
        if step == 0:
            evidence = validate(values)
        else:
            forward_ms.append(elapsed_forward)
            backward_ms.append(elapsed_backward)
        del loss, values
    return {"autograd_forward": statistics(forward_ms), "backward_only": statistics(backward_ms),
            "gradient_evidence": evidence}


def profile_forward(model, inputs, history, repeats):
    projector = model.spatial.input_representation
    projections = []
    hook = projector.register_forward_hook(lambda _, args, value: projections.append(value))
    try:
        with torch.no_grad():
            spatial, temporal = model.encode(inputs, history)
    finally:
        hook.remove()
    check(len(projections) == 1, "Current input projection ran more than once")
    current = projections.pop()
    fallback = {}
    for kind, reference in current.items():
        present = inputs.graph[kind].presence
        has_history = torch.stack([history.branches[name][kind].presence.any(dim=0)
                                   for name in BRANCHES], dim=1).any(dim=1)
        missing_history = present & ~has_history
        fallback[kind] = int(missing_history.sum())
        check(torch.equal(reference[missing_history], temporal[kind][missing_history]), "Temporal fallback differs")
    del current

    with torch.inference_mode():
        values, stats = model.fusion(spatial, temporal, spatial_inputs=inputs, temporal_inputs=inputs, diagnostics=True)
        shapes = output_shapes(inputs, values)
        integrated = model(inputs, history)
        for kind, output in values.items():
            torch.testing.assert_close(output, integrated[kind], atol=ATOL, rtol=RTOL)
            presence = inputs.graph[kind].presence
            check(not output[~presence].any(), "Absent row was not masked")
        integrated_inference = measure(lambda: model(inputs, history), repeats)
        fusion_inference = measure(lambda: model.fusion(spatial, temporal, spatial_inputs=inputs,
                                                        temporal_inputs=inputs), repeats)
        gate_summary = {kind: {"present_rows": entry.present_rows,
                               "mean": float(entry.mean) if entry.mean is not None else None,
                               "low_fraction": float(entry.low_fraction) if entry.low_fraction is not None else None,
                               "high_fraction": float(entry.high_fraction) if entry.high_fraction is not None else None}
                        for kind, entry in stats.items()}
        del values, integrated

    spatial_leaves = {kind: rows.detach().requires_grad_() for kind, rows in spatial.items()}
    temporal_leaves = {kind: rows.detach().requires_grad_() for kind, rows in temporal.items()}
    input_rows = [*spatial_leaves.values(), *temporal_leaves.values()]

    def clear():
        model.fusion.zero_grad(set_to_none=True)
        for rows in input_rows:
            rows.grad = None

    def validate(outputs):
        output_shapes(inputs, outputs)
        evidence = {}
        for name, values in (("spatial", spatial_leaves), ("temporal", temporal_leaves)):
            evidence[name] = {}
            for kind, rows in values.items():
                gradient = gradient_evidence([rows])
                if rows.numel():
                    check(gradient["nonzero_tensors"] == 1, f"{name} {kind} gradient was not exercised")
                evidence[name][kind] = gradient
        return evidence

    isolated = profile_backward(lambda: model.fusion(spatial_leaves, temporal_leaves, spatial_inputs=inputs,
                                                      temporal_inputs=inputs), clear, validate, repeats)
    params = list(model.parameters())
    registrations = [parameter for _, parameter in model.named_parameters(remove_duplicate=False)]
    check(len({id(parameter) for parameter in registrations}) == len(registrations),
          "Combined model registers duplicate parameters")
    check(sum(p.numel() for p in params if p.requires_grad) == 1912044, "Combined unique parameter total differs")
    return {"output_shapes": shapes, "no_history_fallback_rows": fallback,
            "current_projection_calls": 1, "gate_statistics": gate_summary,
            "fusion_gate_macs": sum(rows[0] for rows in shapes.values()) * 256 * 128,
            "fusion_inference": fusion_inference, "fusion_autograd": isolated,
            "integrated_inference": integrated_inference}


def profile_integrated_backward(model, inputs, history, repeats):
    has_history = any(bool(block.presence.any()) for blocks in history.branches.values() for block in blocks.values())

    def validate(outputs):
        output_shapes(inputs, outputs)
        modules = {"shared_input": model.spatial.input_representation, "spatial_edges": model.spatial.edge_encoder,
                   "spatial_layers": model.spatial.layers, "temporal": model.temporal,
                   "fusion": model.fusion}
        gradients = {name: gradient_evidence(list(module.parameters())) for name, module in modules.items()}
        check(all(gradients[name]["nonzero_tensors"] > 0 for name in ("shared_input", "spatial_layers", "fusion")),
              "Shared input, SHGT or fusion gradients were not exercised")
        check(bool(gradients["temporal"]["nonzero_tensors"]) == has_history,
              "Temporal gradient evidence disagrees with historical availability")
        return gradients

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
    result["environment"]["available_bytes_at_initialization"] = available_memory("fusion profiler initialization")
    config = cpu_profile(ROOT)
    check(config["device"] == "cpu" and config["dtype"] == "float32"
          and config["torch_num_threads"] == 4 and config["dataloader_num_workers"] == 0,
          "The accepted CPU profile differs")
    torch.set_num_threads(config["torch_num_threads"])
    torch.manual_seed(2026)
    design = yaml.safe_load((ROOT / "configs/model_design.yaml").read_text(encoding="utf-8"))
    label = "two-graph fusion batch" if args.batch else f"fusion cutoff minute {args.cutoff} ({args.phase})"
    result["available_bytes_before_graph_load"] = available_memory(label)
    loader = GraphLoader(GRAPH_DIRECTORY, ROOT)
    adapter = TensorAdapter.from_loader(loader)
    prepare = HistoryPreparer(loader, adapter.contract, design)
    minutes = BATCH_MINUTES if args.batch else (args.cutoff,)
    samples = [load_sample(loader, adapter, prepare, minute) for minute in minutes]
    inputs, histories = zip(*samples, strict=True)
    model = SpatialTemporalEncoder(adapter.contract, design).eval()
    loader._station_cache.cache_clear()
    del loader, adapter, prepare
    gc.collect()
    result["available_bytes_before_model_execution"] = memory_status()[1]
    result["graphs"] = [graph_evidence(sample) | {
        "history_offsets": {branch: offsets.tolist() for branch, offsets in history.offsets.items()},
    } for sample, history in samples]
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
    message = result.get("blocked_condition", "passed")
    print(f"{result['phase']} {result['cutoff_minutes']}: {message}")
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    sys.exit(main())
