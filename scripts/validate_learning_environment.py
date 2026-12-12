"""Bounded CPU diagnostics for Task 6. Execute from the repository root with .venv."""

import argparse
from collections import Counter
import ctypes
from datetime import datetime, timedelta
import gc
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import HGTConv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_preparation.preprocessing import process_peak_rss
from src.graph_construction.graph_loader import GraphLoader
from src.learning.data.batching import GraphSample, batch_samples
from src.learning.data.device_utils import cpu_profile
from src.learning.data.input_validation import NODE_WIDTHS
from src.learning.data.supervision_adapter import SupervisionAdapter, masked_pairs
from src.learning.data.temporal_adapter import TemporalAdapter
from src.learning.data.tensor_adapter import TensorAdapter
from src.validation.release import Release, check, json_read, sha


GRAPH_DIRECTORY = ROOT / "data/graphs/rstgcn_v1"
SAMPLED_CUTOFFS = {
    "hourly_joint": (0, 8460, 11580, 11640, 21660, 33180, 33240, 36480, 43140),
    "event_driven": (6, 14821, 34351, 38726),
}
HISTORY_CUTOFF = 21661
HISTORY_SPEC = {"recent": 2, "daily": 1, "weekly": 1, "event": 2}


def memory_status():
    if sys.platform == "win32":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        *((name, ctypes.c_ulonglong) for name in (
                            "total", "available", "page_total", "page_available",
                            "virtual_total", "virtual_available", "extended_available"))]

        value = MemoryStatus()
        value.length = ctypes.sizeof(value)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
            raise ctypes.WinError()
        return value.total, value.available
    if sys.platform.startswith("linux"):
        info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        return tuple(int(info[key].split()[0]) * 1024 for key in ("MemTotal", "MemAvailable"))
    return None, None


def verify_frozen():
    manifest_path = ROOT / "configs/data_layer_release.json"
    frozen = json_read(manifest_path)
    check(frozen["release_status"] == "accepted_and_frozen", "Accepted freeze status differs")
    inventory = Release(ROOT).verify(logical=True)
    for reference, observed in (
        ("architecture_sha256", "architecture_sha256"), ("source_hashes", "sources"),
        ("upstream_release_manifests", "manifests"), ("configuration_sha256", "configs"),
        ("production_table_inventory", "tables"), ("upstream_metadata_sha256", "extra_metadata"),
    ):
        check(frozen[reference] == inventory[observed], f"Frozen inventory differs: {reference}")
    for item in frozen["validation_reports"].values():
        check(sha(ROOT / item["path"]) == item["sha256"], f"Frozen report differs: {item['path']}")
    return {"release": frozen["release_identifier"], "status": frozen["release_status"],
            "freeze_sha256": sha(manifest_path), "architecture_sha256": inventory["architecture_sha256"],
            "raw_files": len(inventory["sources"]), "table_counts": {key: len(value) for key, value in inventory["tables"].items()},
            "validated_report_hashes": len(frozen["validation_reports"])}


def synthetic_snapshot(contract, *, train_ids=(7, 9), station_ids=(1, 4, 8), minute=11580):
    def block(spec, count, name):
        data = np.arange(count * len(spec.columns), dtype=np.float32).reshape(count, len(spec.columns)) / 100
        for key in (*spec.binary, *spec.missing):
            data[:, spec.columns.index(key)] = 0
        return {name: data, "feature_names": spec.columns,
                "categorical": {key: np.full(count, low, np.int32) for key, (low, _) in spec.categories.items()},
                "validity": {key: np.ones(count, np.bool_) for key in spec.validity}}

    cutoff = datetime(2024, 9, 1) + timedelta(minutes=minute)
    snap = {"cutoff": cutoff, "cutoff_minute": minute, "mode": "hourly_joint", "global_to_local": {}, "relations": {}}
    for kind, keys in (("train_node", train_ids), ("station_node", station_ids)):
        names = [f"00123/run-{i}" if kind == "train_node" else f"ST{i}" for i in keys]
        snap[kind] = block(contract.nodes[kind], len(keys), "x") | {
            "global_index": np.asarray(keys, dtype=np.uint32), "identity": np.asarray(names, dtype=str),
            "presence": np.ones(len(keys), dtype=np.bool_)}
        snap["global_to_local"][kind] = {key: i for i, key in enumerate(keys)}
    for relation, spec in contract.edges.items():
        source, name, dest = relation
        size = tuple(len(snap[kind]["global_index"]) for kind in (source, dest))
        endpoints = np.empty((2, 0), dtype=np.int64)
        parallel = name in ("scheduled_to_visit", "scheduled_train")
        if all(size):
            endpoints = np.array([[0, 0], [0, 0]] if parallel else [[0], [size[1] - 1]], dtype=np.int64)
        count = endpoints.shape[1]
        snap["relations"][relation] = block(spec, count, "edge_attr") | {
            "edge_index": endpoints, "audit": {"scheduled_visit_id": np.arange(101, 101 + count)}}
        if parallel and count:
            snap["relations"][relation]["categorical"]["station_step"][1] = 2
        if name == "latest_observed_at" and count and size[1] > 1:
            snap["relations"][relation]["edge_index"][1, 0] = 0
    return snap


def reconcile_graph(adapter, snapshot, inputs):
    graph = inputs.graph
    check(graph.metadata() == (list(adapter.contract.nodes), list(adapter.contract.edges)), "PyG metadata differs")
    for key, spec in (adapter.contract.nodes | adapter.contract.edges).items():
        is_node = isinstance(key, str)
        original = snapshot[key] if is_node else snapshot["relations"][key]
        tensor = graph[key]
        field = "x" if is_node else "edge_attr"
        check(tensor[field].is_contiguous() and tensor[field].dtype == torch.float32
              and np.array_equal(tensor[field].numpy(), original[field]), f"{key}: numerical tensor differs")
        for name in spec.categories:
            cat = tensor[f"category_{name}"]
            check(cat.dtype == torch.int64 and np.array_equal(cat.numpy(), original["categorical"][name]),
                  f"{key}: category differs")
        for channel, names in (("missing", spec.missing), ("binary", spec.binary)):
            check(tensor[channel].dtype == torch.bool
                  and np.array_equal(tensor[channel].numpy(), original[field][:, [spec.columns.index(n) for n in names]]),
                  f"{key}: {channel} mask differs")
        for i, name in enumerate(spec.validity):
            check(tensor.validity.dtype == torch.bool
                  and np.array_equal(tensor.validity[:, i].numpy(), original["validity"][name]), f"{key}: validity differs")
        if is_node:
            check(inputs.identity.identities[key] == tuple(original["identity"])
                  and inputs.identity.global_to_local[key] == snapshot["global_to_local"][key], f"{key}: identity differs")
            fields = ("global_index", "presence")
        else:
            fields = ("edge_index",)
            if key[1] in ("scheduled_to_visit", "scheduled_train"):
                check(tensor.scheduled_visit_id.dtype == torch.int64
                      and np.array_equal(tensor.scheduled_visit_id.numpy(), original["audit"]["scheduled_visit_id"]),
                      f"{key}: visit occurrence differs")
        for name in fields:
            dtype = torch.bool if name == "presence" else torch.int64
            check(tensor[name].dtype == dtype and np.array_equal(tensor[name].numpy(), original[name]), f"{key}: {name} differs")


class DiagnosticHGT(nn.Module):
    """Disposable forward/backward check using HGTConv and type-specific projections."""

    def __init__(self, graph):
        super().__init__()
        self.project = nn.ModuleDict({kind: nn.Linear(width, 8) for kind, width in NODE_WIDTHS.items()})
        self.conv = HGTConv(8, 8, graph.metadata(), heads=2)

    def forward(self, graph):
        return self.conv({kind: self.project[kind](x) for kind, x in graph.x_dict.items()}, graph.edge_index_dict)


def smoke_gradient(graph, sample=None, repetitions=1):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(6024)
        model = DiagnosticHGT(graph)
    forward_ms, backward_ms, selected = [], [], {}
    for _ in range(repetitions):
        model.zero_grad(set_to_none=True)
        start = perf_counter()
        outputs = model(graph)
        forward_ms.append((perf_counter() - start) * 1000)
        check(set(outputs) == NODE_WIDTHS.keys() and all(
            value.shape == (graph[kind].num_nodes, 8) and torch.isfinite(value).all()
            for kind, value in outputs.items()), "HGTConv output is missing, nonfinite or wrongly shaped")
        if sample is None:
            loss = sum(value.square().mean() for value in outputs.values())
        else:
            train = sample.supervision.train
            station = sample.supervision.station
            run_index = sample.queries.rows["run_local_index"]
            train_pairs = masked_pairs(outputs["train_node"][run_index, 0], train["arrival_delay_minutes"], train["arrival_mask"])
            station_pairs = masked_pairs(outputs["station_node"][station["station_local_index"], 0],
                                         station["target_mean_minutes"], station["target_available"])
            selected = {"available_train_arrivals": len(train_pairs[0]), "available_station_targets": len(station_pairs[0])}
            check(all(selected.values()), "Real gradient fixture lacks supervised targets")
            loss = sum((prediction - target).square().mean() for prediction, target in (train_pairs, station_pairs))
        check(torch.isfinite(loss), "Diagnostic loss is not finite")
        start = perf_counter()
        loss.backward()
        backward_ms.append((perf_counter() - start) * 1000)
        check(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
              and all(model.project[kind].weight.grad.count_nonzero() for kind in NODE_WIDTHS),
              "Missing, nonfinite or zero type projection gradient")
    return {"forward": statistics(forward_ms), "backward": statistics(backward_ms), **selected}


def statistics(times):
    return {"median_ms": round(float(np.median(times)), 3), "p95_ms": round(float(np.percentile(times, 95)), 3),
            "repetitions": len(times)}


def measure(operation, repetitions):
    times = []
    for _ in range(repetitions):
        start = perf_counter()
        result = operation()
        times.append((perf_counter() - start) * 1000)
        del result
    return statistics(times)


def graph_evidence(inputs):
    graph = inputs.graph
    visits = graph["train_node", "scheduled_to_visit", "station_node"]
    return {"cutoff": inputs.identity.cutoff.isoformat(), "cutoff_minute": inputs.identity.cutoff_minute,
            "family": inputs.identity.family, "split": inputs.identity.split,
            "nodes": {kind: list(graph[kind].x.shape) for kind in graph.node_types},
            "edges": {key[1]: list(graph[key].edge_attr.shape) for key in graph.edge_types},
            "overlapping_service_count": sum(n > 1 for n in Counter(inputs.identity.train_services).values()),
            "parallel_scheduled_edges_beyond_first": visits.num_edges - torch.unique(visits.edge_index, dim=1).shape[1],
            "numerical_tensor_bytes": sum(store[name].numel() * store[name].element_size()
                                          for store in graph.stores for name in ("x", "edge_attr") if name in store)}


def validate():
    profile = cpu_profile(ROOT)
    total, available = memory_status()
    check(available is None or available >= 2 * 1024**3, f"Task 6 needs at least 2 GiB available RAM, found {available} bytes")
    check(Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(), "Run validation with the project .venv")
    check(profile["device"] == "cpu" and profile["dtype"] == "float32"
          and profile["maximum_initial_smoke_test_batch_size"] >= 2, "Expected a CPU float32 profile allowing batch size two")
    environment = {"python_executable": sys.executable, "python": platform.python_version(), "os": platform.platform(),
                   "logical_cpus": os.cpu_count(), "default_torch_threads": torch.get_num_threads(),
                   "physical_memory_bytes": total, "available_memory_bytes_before_run": available,
                   "dependencies": {key: metadata.version(key) for key in
                                    ("pip", "torch", "torch-geometric", "numpy", "polars", "pyarrow", "PyYAML", "pytest")},
                   "cuda_available": torch.cuda.is_available(), "torch_cuda_build": torch.version.cuda,
                   "optional_extensions": {key: importlib.util.find_spec(key) is not None for key in
                                           ("pyg_lib", "torch_scatter", "torch_sparse")}}
    check(environment["python"] == "3.12.2" and environment["dependencies"]["torch"] == "2.15.0+cpu"
          and environment["dependencies"]["torch-geometric"] == "2.8.1"
          and environment["dependencies"]["pip"] == "26.3", "Framework environment differs from Task 6 baseline")
    check((torch.ones(2) @ torch.ones(2)).item() == 2.0, "CPU tensor operation differs")
    torch.set_num_threads(profile["torch_num_threads"])
    environment["configured_torch_threads"] = torch.get_num_threads()
    audit = verify_frozen()
    cold = measure(lambda: GraphLoader(GRAPH_DIRECTORY, ROOT), 3)
    gc.collect()
    loader = GraphLoader(GRAPH_DIRECTORY, ROOT)
    adapter = TensorAdapter.from_loader(loader)
    labels = SupervisionAdapter(loader)
    temporal = TemporalAdapter(loader, adapter.contract)
    synthetic_source = synthetic_snapshot(adapter.contract)
    synthetic = TensorAdapter(adapter.contract)
    synthetic_input = synthetic.convert(synthetic_source)
    reconcile_graph(synthetic, synthetic_source, synthetic_input)
    synth_times = smoke_gradient(synthetic_input.graph, repetitions=5)

    coverage, training = [], []
    for family, points in SAMPLED_CUTOFFS.items():
        for minute in points:
            raw = loader.get_graph_snapshot(minute, family)
            inputs = adapter.convert(raw)
            reconcile_graph(adapter, raw, inputs)
            queries = labels.issue(inputs)
            target = labels.retrieve(queries)
            evidence = graph_evidence(inputs)
            evidence["supervision"] = {name: len(value) if value is not None else 0 for name, value in
                                       zip(("train", "station", "groups", "members"), vars(target).values())}
            evidence["available_train_arrivals"] = int(target.train["arrival_mask"].sum())
            coverage.append(evidence)
            if family == "hourly_joint" and minute in (11580, 11640):
                training.append(GraphSample(inputs, queries, target))
    hist_raw = loader.get_graph_history(HISTORY_CUTOFF, HISTORY_SPEC)
    history = temporal.convert(HISTORY_CUTOFF, hist_raw)
    irregular = temporal.get(22, {"event": 4}).branches["event"]
    check(irregular.time_offsets.tolist() == [-16, -13, -11, -1], "Irregular event cutoffs changed")
    batched = batch_samples(training).to("cpu")
    gradient = smoke_gradient(training[0].inputs.graph, training[0], repetitions=5)
    graph_raw = loader.get_graph_snapshot(11580)
    prepared = adapter.prepare(graph_raw)
    runtime = {
        "graph_loader_init_with_hashes": cold,
        "graph_to_tensor_packing": measure(lambda: adapter.prepare(graph_raw), 7),
        "heterodata_construction": measure(lambda: adapter.build(prepared), 7),
        "query_tensor_issuance_including_reads": measure(lambda: labels.issue(training[0].inputs), 5),
        "supervision_retrieval_and_conversion": measure(lambda: labels.retrieve(training[0].queries), 5),
        "temporal_alignment": measure(lambda: temporal.convert(HISTORY_CUTOFF, hist_raw), 5),
        "two_snapshot_batch": measure(lambda: batch_samples(training), 5),
        "synthetic_forward": synth_times["forward"], "synthetic_backward": synth_times["backward"],
        "real_forward": gradient["forward"], "real_backward": gradient["backward"],
    }
    pip = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True, check=True)
    return {"environment": environment, "resource_profile": profile, "frozen_integrity": audit, "pip_check": pip.stdout.strip(),
            "sampled_cutoffs": coverage, "synthetic": graph_evidence(synthetic_input),
            "gradients": {"synthetic": synth_times, "real_training_cutoff_11580": gradient},
            "temporal": {"anchor_cutoff_minute": HISTORY_CUTOFF, "specification": HISTORY_SPEC,
                         "irregular_event_example": {"anchor_cutoff_minute": 22,
                                                     "time_offsets": irregular.time_offsets.tolist()},
                         "runs_in_union": len(history.train_run_index), "branches": {
                             name: {"time_offsets": b.time_offsets.tolist(),
                                    "station_shape": list(b.station_history.shape), "train_shape": list(b.train_history.shape),
                                    "absent_train_cells": int((~b.train_presence).sum())} for name, b in history.branches.items()}},
            "batch": {"size": len(batched.identities),
                      "nodes": {kind: batched.graph[kind].num_nodes for kind in batched.graph.node_types},
                      "queries": len(batched.queries),
                      "edges": {key[1]: batched.graph[key].num_edges for key in batched.graph.edge_types}},
            "runtime": runtime, "peak_process_rss_bytes": process_peak_rss()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the bounded diagnostic evidence as JSON")
    args = parser.parse_args()
    result = validate()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"PASS CPU/PyG diagnostics, {len(result['sampled_cutoffs'])} real snapshots, 35 frozen Parquet tables")
    print(f"PASS synthetic and training HGTConv forward/backward. {result['pip_check']}")
    print(f"Peak process RSS {result['peak_process_rss_bytes'] / 1024**2:.1f} MiB. DEFERRED CUDA and Task 7 design.")


if __name__ == "__main__":
    main()
