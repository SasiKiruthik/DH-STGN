"""Process-local CPU inputs. One immutable release and feature contract per loader."""
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import polars as pl
import torch
import yaml

from ...graph_construction.graph_loader import GraphLoader
from ...validation.release import sha
from ..data.batching import GraphSample, batch_samples
from ..data.forecast_inputs import ForecastIssuer, batch_issued_forecasts
from ..data.supervision_adapter import SupervisionAdapter
from ..data.tensor_adapter import TensorAdapter
from ..models.temporal_history import HistoryPreparer

ROOT = Path(__file__).resolve().parents[3]
GRAPHS = ROOT / "data/graphs/rstgcn_v1"
RELEASE = "309a5f6234712e2c3269847668cbd2e6398deba58dbed73f34d00df20d3d6f27"
H, E = "hourly_joint", "event_driven"
DESIGN, TRAIN = [yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text(encoding="utf8"))
                 for name in ("model_design", "training_initial")]


def index(family, split):
    if family not in (H, E) or split not in ("train", "validation"):
        raise ValueError("Unexpected partition or family")
    path = "graph_snapshot_index.parquet" if family == H else "dynamic/event_cutoff_index.parquet"
    return (pl.scan_parquet(GRAPHS / path).filter(pl.col("split") == split)
            .select("cutoff_minute", "active_train_nodes").sort("cutoff_minute").collect())


def timed(stats, key, fn, device="cpu"):
    if stats.get("overlap") and torch.device(device).type == "cuda":
        # Production measures whole updates. Avoid barriers between individual stages.
        return fn()
    def sync():
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
    sync()
    start = perf_counter()
    value = fn()
    sync()
    stats[key] = stats.get(key, 0.) + (perf_counter() - start) * 1000
    return value


class Inputs:
    def __init__(self, optimized=True):
        if sha(ROOT / "configs/data_layer_release.json") != RELEASE:
            raise ValueError("Release mismatch")
        self.loader = GraphLoader(GRAPHS, ROOT)
        if optimized:
            # Station values depend only on release and hour, even for event queries.
            self.loader._station_cache = lru_cache(128)(self.loader._station_at)
        self.adapter = TensorAdapter.from_loader(self.loader)
        self.history = HistoryPreparer(self.loader, self.adapter.contract, DESIGN)
        self.issue = ForecastIssuer(self.loader)
        self.labels = SupervisionAdapter(self.loader)
        self.allowed = {(int(t), f): s for s in ("train", "validation") for f in (H, E)
                        for t in index(f, s)["cutoff_minute"]}
        self.cache = {}
        self.limit = 8 if optimized else 0

    def cached(self, key, graph):
        # Include exact current axis order, window positions and presence masks.
        axes = tuple((graph.graph[k].global_index.numpy().tobytes(),
                      graph.graph[k].presence.numpy().tobytes()) for k in self.adapter.contract.nodes)
        identity = (RELEASE, graph.contract_sha256, key, axes,
                    tuple(self.history.positions(key[0]).items()))
        if identity in self.cache:
            return self.cache[identity]
        value = self.history.prepare(graph)
        if self.limit:
            if len(self.cache) >= self.limit:
                self.cache.pop(next(iter(self.cache)))
            self.cache[identity] = value
        return value

    def get(self, key, stats, split="train"):
        if self.allowed.get(key) != split:
            raise ValueError("Unexpected cutoff partition")
        g = timed(stats, "graph", lambda: self.adapter.convert(self.loader.get_graph_snapshot(*key)))
        if g.identity.split != split:
            raise ValueError("Snapshot split mismatch")
        h = timed(stats, "history", lambda: self.cached(key, g))
        i = timed(stats, "issue", lambda: self.issue.issue(g))
        horizons = tuple(sorted(set(i.station["horizon_hours"].tolist())))
        labels = timed(stats, "labels", lambda: self.labels.retrieve(
            i.train_queries, horizons=horizons, hierarchy=split == "train"))
        return g, h, i, labels


def combine(samples):
    if len(samples) == 1:
        return samples[0]
    batch = batch_samples([GraphSample(g, i.train_queries, labels) for g, _, i, labels in samples])
    return (batch, tuple(s[1] for s in samples),
            batch_issued_forecasts(batch, tuple(s[2] for s in samples)), batch.supervision)


def move(sample, device):
    g, h, i, labels = sample
    histories = tuple(x.to(device) for x in h) if isinstance(h, tuple) else h.to(device)
    return g.to(device), histories, i.to(device), labels.to(device)
