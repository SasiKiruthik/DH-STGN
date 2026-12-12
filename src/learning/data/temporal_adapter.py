"""Align bounded frozen histories by global station and candidate-run identity."""

from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np
import torch

from .device_utils import resolve_device
from .input_validation import NODE_WIDTHS, owned, require


BRANCHES = ("recent", "daily", "weekly", "event")


@dataclass(frozen=True)
class HistoryBranch:
    time_offsets: torch.Tensor
    station_history: torch.Tensor
    train_history: torch.Tensor
    station_presence: torch.Tensor
    train_presence: torch.Tensor

    def to(self, device):
        device = resolve_device(device)
        return HistoryBranch(**{name: value.to(device) for name, value in vars(self).items()})


@dataclass(frozen=True)
class TemporalInput:
    cutoff_minute: int
    station_global_index: torch.Tensor
    train_run_index: torch.Tensor
    station_identities: tuple
    train_identities: tuple
    branches: dict

    def to(self, device):
        device = resolve_device(device)
        return replace(self, station_global_index=self.station_global_index.to(device),
                       train_run_index=self.train_run_index.to(device),
                       branches={name: branch.to(device) for name, branch in self.branches.items()})


class TemporalAdapter:
    def __init__(self, loader, contract):
        self.loader = loader
        self.contract = contract

    def get(self, cutoff, specification):
        require(set(specification) <= set(BRANCHES)
                and all(isinstance(count, Integral) and count >= 0 for count in specification.values()),
                "Temporal history needs known branches and nonnegative integer lengths")
        return self.convert(self.loader.minute(cutoff), self.loader.get_graph_history(cutoff, specification))

    def convert(self, cutoff_minute, history):
        require(set(history["branches"]) == set(BRANCHES), "Temporal branch inventory differs")
        stations = dict(self.loader.stations.select("station_index", "station_code").iter_rows())
        station_keys = np.array(sorted(stations), dtype=np.int64)
        run_keys = history["train_run_index"]
        require(run_keys.ndim == 1 and run_keys.dtype.kind in "iu" and (run_keys >= 0).all()
                and (run_keys[1:] > run_keys[:-1]).all(), "Invalid temporal run identity union")
        runs = {}
        branches = {}
        for name in BRANCHES:
            branch = history["branches"][name]
            snapshots = branch["snapshots"]
            offsets = branch["relative_minutes"]
            require(list(offsets) == [snap["cutoff_minute"] - cutoff_minute for snap in snapshots]
                    and all(offset <= 0 for offset in offsets)
                    and all(a < b for a, b in zip(offsets, offsets[1:])), f"{name}: invalid historical time offsets")
            station, station_present = self._align(snapshots, "station_node", station_keys, stations)
            train, train_present = self._align(snapshots, "train_node", run_keys, runs)
            require(np.array_equal(train_present.numpy(), branch["presence"]), f"{name}: frozen run presence differs")
            branches[name] = HistoryBranch(owned(offsets, np.int64), station, train, station_present, train_present)
        require(set(runs) == set(run_keys.tolist()) and len(set(runs.values())) == len(runs),
                "Temporal candidate run identities differ")
        return TemporalInput(cutoff_minute, owned(station_keys, np.int64), owned(run_keys, np.int64),
                             tuple(stations[key] for key in station_keys), tuple(runs[key] for key in run_keys),
                             branches)

    def _align(self, snapshots, kind, axis, known):
        values = torch.zeros((len(snapshots), len(axis), NODE_WIDTHS[kind]), dtype=torch.float32)
        presence = torch.zeros((len(snapshots), len(axis)), dtype=torch.bool)
        for time, snap in enumerate(snapshots):
            block = snap[kind]
            keys = block["global_index"]
            index = np.searchsorted(axis, keys)
            require(len(np.unique(keys)) == len(keys) and (index < len(axis)).all()
                    and np.array_equal(axis[index], keys), f"{kind}: unknown or duplicate history identity")
            data = block["x"]
            mask = block["presence"]
            require(tuple(block["feature_names"]) == self.contract.nodes[kind].columns
                    and data.shape == (len(keys), NODE_WIDTHS[kind]) and data.dtype == np.float32
                    and np.isfinite(data).all() and mask.shape == (len(keys),) and mask.dtype == np.bool_,
                    f"{kind}: invalid frozen history block")
            for key, identity in zip(keys.tolist(), block["identity"], strict=True):
                require(known.setdefault(key, identity) == identity, f"{kind}: history identity changed")
            values[time, index[mask]] = owned(data[mask], np.float32)
            presence[time, index[mask]] = True
        return values, presence
