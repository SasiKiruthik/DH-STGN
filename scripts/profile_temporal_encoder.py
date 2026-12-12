"""Run a bounded CPU temporal smoke and profile in a fresh process per cutoff."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import gc
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import torch_geometric
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.profile_spatial_encoder import ATOL, RTOL, available_memory
from scripts.validate_learning_environment import GRAPH_DIRECTORY, measure, memory_status, statistics
from src.data_preparation.preprocessing import process_peak_rss
from src.graph_construction.graph_loader import GraphLoader
from src.learning.data.batching import GraphSample, batch_samples
from src.learning.data.device_utils import cpu_profile
from src.learning.data.tensor_adapter import TensorAdapter
from src.learning.models.spatial_encoder import SpatialEncoder
from src.learning.models.temporal_encoder import TemporalEncoder
from src.learning.models.temporal_history import BRANCHES, REGULAR_BRANCHES, HistoryPreparer
from src.validation.release import check


CASES = {0: "hourly_joint", 26: "event_driven", 11580: "hourly_joint"}


def timed(call):
    start = perf_counter()
    result = call()
    return result, (perf_counter() - start) * 1000


def stage_profile(call, operations, repeats):
    """Sum a stage's calls per graph before calculating repetition percentiles."""
    elapsed = Counter()
    counts = Counter()
    samples = {name: [] for name, _, _ in operations} | {"total": []}
    calls = {}

    def wrap(name, method):
        def record(*args, **kwargs):
            result, milliseconds = timed(lambda: method(*args, **kwargs))
            elapsed[name] += milliseconds
            counts[name] += 1
            return result
        return record

    with ExitStack() as stack:
        for name, owner, method in operations:
            stack.enter_context(patch.object(owner, method, wrap(name, getattr(owner, method))))
        for _ in range(repeats):
            elapsed.clear()
            counts.clear()
            result, elapsed["total"] = timed(call)
            counts["total"] = 1
            del result
            for name in samples:
                samples[name].append(elapsed[name])
                calls.setdefault(name, []).append(counts[name])
    return {name: statistics(times) | {"calls_per_repetition": calls[name]} for name, times in samples.items()}


def check_same_history(left, right):
    for name in BRANCHES:
        check(torch.equal(left.offsets[name], right.offsets[name]), "Offsets vary with history optimization")
        for kind, a in left.branches[name].items():
            b = right.branches[name][kind]
            check(torch.equal(a.numeric, b.numeric) and torch.equal(a.presence, b.presence)
                  and all(torch.equal(a.categories[key], b.categories[key]) for key in a.categories),
                  f"History optimization changed {name} {kind}")


def check_history(loader, preparer, current, history, projector):
    """Reconcile actual offsets and rows against the original full frozen snapshot API."""
    issue = current.identity.cutoff_minute
    floor = issue // 60 * 60
    expected = {
        "recent": [t for t in range(0, issue, 60)][-12:],
        "daily": [floor - 1440 * k for k in range(7, 0, -1) if floor >= 1440 * k],
        "weekly": [floor - 10080 * k for k in range(3, 0, -1) if floor >= 10080 * k],
        "event": loader.event_cutoffs[loader.event_cutoffs < issue][-8:].tolist(),
    }
    validated = []
    union = set()
    snapshot_counts = Counter()
    keys = Counter(key for branch in preparer.positions(issue).values() for key in branch)
    for (minute, mode), count in keys.items():
        raw = loader.get_node_snapshot(minute, mode, train_run_ids=history.global_ids["train_node"])
        union.update(map(int, raw["active_run_indices"]))
        snapshot_counts["unrestricted_train_rows"] += count * len(raw["active_run_indices"])
        snapshot_counts["bounded_train_rows"] += count * len(raw["train_node"]["x"])
    for name, minutes in expected.items():
        check(history.offsets[name].tolist() == [minute - issue for minute in minutes], f"{name} clock differs")
        for pos in {0, len(minutes) - 1} if minutes else ():
            mode = "event_driven" if name == "event" else "hourly_joint"
            raw = loader.get_graph_snapshot(minutes[pos], mode)
            validated.append([name, minutes[pos], mode])
            for kind, ids in history.global_ids.items():
                expected_rows = np.array([raw["global_to_local"][kind].get(key, -1) for key in ids], dtype=np.int64)
                present = expected_rows >= 0
                block = history.branches[name][kind]
                check(np.array_equal(block.presence[pos], present), f"{name} {kind} presence/order differs")
                source = expected_rows[present]
                check(np.array_equal(block.numeric[pos, present], raw[kind]["x"][source]), "Historical numeric rows differ")
                for field, values in block.categories.items():
                    check(np.array_equal(values[pos, present], raw[kind]["categorical"][field][source])
                          and not bool(values[pos, ~present].any()), f"Historical {field} differs")
    check(history.contract_sha256 == projector.contract_sha256, "Historical shared projection contract differs")
    return {"positions_minutes": expected, "offsets_minutes": {k: v.tolist() for k, v in history.offsets.items()},
            "historical_train_union_size": len(union), "reconciled_full_snapshot_positions": validated,
            "historical_snapshot_requests_without_reuse": sum(keys.values()),
            "historical_snapshot_requests_with_reuse": len(keys), "train_feature_rows": dict(snapshot_counts)}


def complexity(history, design):
    hidden = design["hidden_dim"]
    costs = {}
    for name in BRANCHES:
        length = len(history.offsets[name])
        kind_costs = {}
        for kind, data in history.branches[name].items():
            total = data.presence.shape[1]
            active = int(data.presence.any(dim=0).sum())
            present = int(data.presence.sum())
            rows = length * active
            projection = rows * design["input"]["projection_widths"][kind] * hidden
            regular = (rows * 2 * hidden**2 * design["temporal"]["convolution_kernel_size"]
                       * len(design["temporal"][name]["dilations"])) if name in REGULAR_BRANCHES else 0
            event = present * 2 * (2 * hidden + 1) * hidden if name == "event" else 0
            raw = (data.numeric, data.presence, *data.categories.values())
            kind_costs[kind] = {
                "current_nodes": total, "supplied_positions": length, "available_nodes": active,
                "available_node_time_positions": present, "projected_node_time_rows": rows,
                "historical_input_projection_macs": projection, "regular_convolution_macs": regular,
                "irregular_recurrence_macs": event,
                "branch_score_and_combination_macs": (active + total) * hidden,
                "raw_aligned_tensor_bytes": sum(x.numel() * x.element_size() for x in raw),
                "projected_history_tensor_bytes": rows * hidden * 4,
            }
        costs[name] = kind_costs
    totals = Counter()
    for kinds in costs.values():
        for values in kinds.values():
            totals.update({name: value for name, value in values.items() if name.endswith(("_macs", "_bytes"))})
    # Elapsed affine is evaluated once per position for each node type when a projection runs.
    totals["elapsed_affine_macs"] = sum(24 * values["supplied_positions"] for kinds in costs.values()
                                        for values in kinds.values() if values["available_nodes"])
    totals["raw_aligned_tensor_bytes"] += sum(x.numel() * x.element_size() for x in history.offsets.values())
    return {"by_branch_and_type": costs, "totals": dict(totals)}


def profile_gradients(call, modules, repeats):
    storage = {}
    logical_bytes = 0

    def pack(tensor):
        nonlocal logical_bytes
        logical_bytes += tensor.numel() * tensor.element_size()
        underlying = tensor.untyped_storage()
        storage[underlying.data_ptr()] = underlying.nbytes()
        return tensor.detach()

    def loss(output):
        return sum(value[:, :8].square().sum() / max(len(value), 1) for value in output.values())

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        value = loss(call())
    value.backward()
    del value
    evidence = {name: {"finite": True, "gradient_tensors": 0, "parameter_tensors": 0}
                for name, _ in modules}
    for name, module in modules:
        parameters = list(module.parameters())
        gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
        evidence[name]["parameter_tensors"] = len(parameters)
        evidence[name]["gradient_tensors"] = len(gradients)
        evidence[name]["finite"] = all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
        check(evidence[name]["finite"], f"Non-finite gradient in {name}")
    forwards, backwards = [], []
    for _ in range(repeats):
        for _, module in modules:
            module.zero_grad(set_to_none=True)
        output, forward_ms = timed(call)
        value = loss(output)
        _, backward_ms = timed(value.backward)
        forwards.append(forward_ms)
        backwards.append(backward_ms)
        del output, value
    return evidence, {"logical_saved_tensor_bytes": logical_bytes, "unique_saved_storage_bytes": sum(storage.values()),
                      "autograd_forward": statistics(forwards), "backward_only": statistics(backwards)}


def profile_case(loader, adapter, spatial, temporal, design, minute, repeats, part):
    mode = CASES[minute]
    available = available_memory(f"temporal frozen cutoff {minute}")
    raw, graph_ms = timed(lambda: loader.get_graph_snapshot(minute, mode))
    current = adapter.convert(raw)
    del raw
    prepare = HistoryPreparer(loader, adapter.contract, design)
    history, history_ms = timed(lambda: prepare.prepare(current))
    projector = spatial.input_representation
    call = lambda **options: temporal(current, history, projector, **options)
    result = {"status": "passed", "cutoff_minute": minute, "cutoff": current.identity.cutoff.isoformat(),
              "mode": mode, "split": current.identity.split, "available_memory_at_start_bytes": available}
    if part == "optimization":
        return result | profile_model_optimization(current, history, projector, temporal, repeats)

    evidence = check_history(loader, prepare, current, history, projector)
    baseline = prepare.prepare(current, restrict_runs=False, reuse_snapshots=False)
    check_same_history(history, baseline)
    del baseline
    gathering = [
        ("history_snapshot_retrieval", loader, "get_node_snapshot"),
        ("candidate_and_station_alignment", prepare, "_alignment"),
        ("historical_categorical_gathering", prepare, "_categories"),
    ]
    gather_stages = stage_profile(lambda: prepare.prepare(current), gathering, repeats)
    gather_variants = {
        "bounded_reused": gather_stages.pop("total"),
        "unbounded_reused": measure(lambda: prepare.prepare(current, restrict_runs=False), repeats),
        "bounded_without_reuse": measure(lambda: prepare.prepare(current, reuse_snapshots=False), repeats),
    }
    projection = [("shared_historical_projection", projector, "project_history")]
    branches = [(name, temporal.regular[name], "forward") for name in REGULAR_BRANCHES]
    with torch.inference_mode():
        output, diagnostic = call(diagnostics=True)
        original = projector(current)
        for kind, values in output.items():
            mask = diagnostic[kind].availability
            check(values.shape == (current.graph[kind].num_nodes, 128) and bool(torch.isfinite(values).all()),
                  "Temporal output shape or finite check failed")
            check(torch.equal(values[~mask.any(dim=1)], original[kind][~mask.any(dim=1)]), "Fallback differs")
            check(torch.equal(mask, torch.stack([history.branches[name][kind].presence.any(dim=0)
                                                 for name in BRANCHES], dim=1)), "Availability differs")
            check(not bool(diagnostic[kind].weights[~mask].any()), "Unavailable branch received weight")
            torch.testing.assert_close(diagnostic[kind].weights.sum(dim=1), mask.any(dim=1).float(), atol=ATOL, rtol=RTOL)
        check(not bool(diagnostic["train_node"].availability[:, 2].any()), "Weekly train history must be absent")
        if minute == 11580:
            check(bool(diagnostic["station_node"].availability[:, 2].all()), "Weekly station branch is unavailable")
        stages = stage_profile(call, projection + branches + [("event", temporal.event, "forward"),
                                                               ("branch_fusion", temporal.fusion, "forward")], repeats)
    inference = stages.pop("total")
    return result | {
        "overlapping_service_count": sum(count > 1 for count in Counter(current.identity.train_services).values()),
        "output_shapes": {kind: list(value.shape) for kind, value in output.items()},
        "history": evidence, "complexity": complexity(history, design),
        "timings": {"first_current_snapshot": statistics([graph_ms]), "first_history_preparation": statistics([history_ms]),
                    "gather_stages": gather_stages, "gather_variants": gather_variants, "model_stages": stages,
                    "complete_inference": inference},
    }


def profile_backward(current, history, projector, temporal, repeats, available):
    # The 2 GiB guard was applied before loading this graph and allocating its history.
    available_at_backward = memory_status()[1]
    gradients, timings = profile_gradients(lambda: temporal(current, history, projector),
                                           (("shared_input", projector), ("temporal", temporal)), repeats)
    check(gradients["shared_input"]["gradient_tensors"] > 0, "Shared input gradient path was not exercised")
    if current.identity.cutoff_minute == 11580:
        check(gradients["temporal"]["gradient_tensors"] == gradients["temporal"]["parameter_tensors"],
              "Reference graph did not exercise every temporal parameter tensor")
    return {"status": "passed", "cutoff_minute": current.identity.cutoff_minute,
            "cutoff": current.identity.cutoff.isoformat(), "mode": current.identity.family,
            "split": current.identity.split, "available_memory_at_start_bytes": available,
            "available_memory_at_backward_start_bytes": available_at_backward, "gradients": gradients,
            "timings": timings}


@torch.inference_mode()
def profile_model_optimization(current, history, projector, temporal, repeats):
    """Compare optimized and dense kernels on deterministically spaced current rows."""
    available = memory_status()[1]
    projected = projector(current)
    subsets = {}
    for kind, current_latent in projected.items():
        count = len(current_latent)
        rows = torch.arange(min(count, 192)) * count // max(min(count, 192), 1)
        blocks = {}
        for name in BRANCHES:
            block = history.branches[name][kind]
            blocks[name] = replace(block, numeric=block.numeric[:, rows], presence=block.presence[:, rows],
                                   categories={key: tensor[:, rows] for key, tensor in block.categories.items()})
        subsets[kind] = (current_latent[rows], current.graph[kind].presence[rows], blocks)

    def evaluate(compact, skip_empty):
        result = {}
        for kind, (latent, presence, blocks) in subsets.items():
            readouts, masks = zip(*(temporal._branch(name, blocks[name], history.offsets[name], kind, projector,
                                                     latent, compact, skip_empty) for name in BRANCHES), strict=True)
            result[kind], _ = temporal.fusion(torch.stack(readouts, dim=1), torch.stack(masks, dim=1), latent, presence)
        return result

    fast = evaluate(True, True)
    dense = evaluate(False, False)
    for kind in fast:
        torch.testing.assert_close(fast[kind], dense[kind], atol=ATOL, rtol=RTOL)
    return {"available_memory_at_subset_start_bytes": available,
            "node_counts": {kind: len(subset[0]) for kind, subset in subsets.items()},
            "available_nodes": {kind: {name: int(block.presence.any(dim=0).sum()) for name, block in subset[2].items()}
                                for kind, subset in subsets.items()},
            "timings": {"unoptimized": measure(lambda: evaluate(False, False), repeats),
                        "skip_empty_only": measure(lambda: evaluate(False, True), repeats),
                        "skip_empty_and_compact": measure(lambda: evaluate(True, True), repeats)}}


def profile_batch(loader, adapter, spatial, temporal, design, repeats):
    available = available_memory("independent temporal batch")
    inputs = [adapter.convert(loader.get_graph_snapshot(minute, CASES[minute])) for minute in (0, 26)]
    prepare = HistoryPreparer(loader, adapter.contract, design)
    histories = tuple(prepare.prepare(current) for current in inputs)
    batch = batch_samples(map(GraphSample, inputs))
    projector = spatial.input_representation
    with torch.inference_mode():
        separate = [temporal(current, history, projector) for current, history in zip(inputs, histories, strict=True)]
        combined = temporal(batch, histories, projector)
        for kind, value in combined.items():
            torch.testing.assert_close(value, torch.cat([result[kind] for result in separate]), atol=ATOL, rtol=RTOL)
        timings = measure(lambda: temporal(batch, histories, projector), repeats)
    return {"status": "passed", "cutoff_minutes": [0, 26], "available_memory_at_start_bytes": available,
            "output_shapes": {kind: list(value.shape) for kind, value in combined.items()}, "inference": timings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = parser.add_mutually_exclusive_group(required=True)
    cases.add_argument("--cutoff", type=int, choices=CASES)
    cases.add_argument("--batch", action="store_true")
    parser.add_argument("--part", choices=("forward", "backward", "optimization"), default="forward")
    parser.add_argument("--repeats", type=int, default=3, choices=range(1, 6))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    initial = available_memory("temporal profile initialization")
    config = cpu_profile(ROOT)
    check(config["device"] == "cpu" and config["dtype"] == "float32"
          and config["torch_num_threads"] == 4 and config["dataloader_num_workers"] == 0,
          "The accepted local CPU profile differs")
    torch.set_num_threads(config["torch_num_threads"])
    torch.manual_seed(2026)
    design = yaml.safe_load((ROOT / "configs/model_design.yaml").read_text(encoding="utf-8"))
    loader, loader_ms = timed(lambda: GraphLoader(GRAPH_DIRECTORY, ROOT))
    adapter = TensorAdapter.from_loader(loader)
    spatial, spatial_ms = timed(lambda: SpatialEncoder(adapter.contract, design).eval())
    temporal, model_ms = timed(lambda: TemporalEncoder(design).eval())
    if args.batch:
        run = profile_batch(loader, adapter, spatial, temporal, design, args.repeats)
    elif args.part == "backward":
        available = available_memory(f"temporal frozen cutoff {args.cutoff}")
        current = adapter.convert(loader.get_graph_snapshot(args.cutoff, CASES[args.cutoff]))
        history = HistoryPreparer(loader, adapter.contract, design).prepare(current)
        # This profile isolates model autograd from the input loader and its cache.
        loader._station_cache.cache_clear()
        del loader, adapter
        gc.collect()
        run = profile_backward(current, history, spatial.input_representation, temporal, args.repeats, available)
    else:
        run = profile_case(loader, adapter, spatial, temporal, design, args.cutoff, args.repeats, args.part)
    result = {
        "environment": {"device": "cpu", "dtype": "float32", "python": platform.python_version(),
                        "pytorch": torch.__version__, "pyg": torch_geometric.__version__, "threads": 4, "workers": 0,
                        "total_physical_memory_bytes": memory_status()[0], "initial_available_bytes": initial},
        "cold_initialization": {"loader": statistics([loader_ms]), "spatial_and_shared_input": statistics([spatial_ms]),
                                "temporal": statistics([model_ms])},
        "run": run, "process_peak_working_set_bytes": process_peak_rss(),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{'Independent batch' if args.batch else f'Cutoff {args.cutoff}'} passed. Evidence in {args.output}")


if __name__ == "__main__":
    main()
