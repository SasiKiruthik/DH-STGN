"""Prepare strictly pre-issue node histories on each sample's current node axes."""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
import torch

from ..data.device_utils import resolve_device
from ..data.input_validation import require
from ..data.tensor_adapter import GraphInput, SnapshotIdentity


REGULAR_BRANCHES = ("recent", "daily", "weekly")
BRANCHES = (*REGULAR_BRANCHES, "event")


@dataclass(frozen=True)
class AlignedHistory:
    """One node type and branch, with time first and current node order second."""

    numeric: torch.Tensor
    categories: dict[str, torch.Tensor]
    presence: torch.Tensor

    def to(self, device):
        return AlignedHistory(self.numeric.to(device), {k: v.to(device) for k, v in self.categories.items()},
                              self.presence.to(device))


@dataclass(frozen=True)
class PreparedHistory:
    identity: SnapshotIdentity
    contract_sha256: str
    global_ids: dict[str, tuple[int, ...]]
    offsets: dict[str, torch.Tensor]
    branches: dict[str, dict[str, AlignedHistory]]

    def to(self, device):
        """Move model inputs and keep identity metadata on the CPU."""
        device = resolve_device(device)
        return replace(self, offsets={key: value.to(device) for key, value in self.offsets.items()},
                       branches={name: {k: v.to(device) for k, v in blocks.items()}
                                 for name, blocks in self.branches.items()})


class HistoryPreparer:
    """Read node inputs through the frozen loader, with reuse limited to this issue."""

    def __init__(self, loader, contract, design):
        self.loader = loader
        self.contract = contract
        self.config = design["temporal"]
        require(self.config["strict_pre_issue"], "Temporal history must strictly precede the issue")

    def positions(self, cutoff):
        """Return chronological (minute, family) pairs for the four approved windows."""
        minute = self.loader.minute(cutoff)
        hour = minute - minute % 60
        positions = {}
        for name in REGULAR_BRANCHES:
            stride = self.config[name]["stride_minutes"]
            end = hour if name == "recent" and minute > hour else hour - stride
            start = end - (self.config[name]["length"] - 1) * stride
            positions[name] = tuple((t, "hourly_joint") for t in range(start, end + 1, stride) if t >= 0)
        right = np.searchsorted(self.loader.event_cutoffs, minute, side="left")
        count = self.config["event"]["length"]
        positions["event"] = tuple((int(t), "event_driven")
                                   for t in self.loader.event_cutoffs[max(0, right - count):right])
        return positions

    @staticmethod
    def _alignment(current_ids, block):
        ids = block["global_index"]
        _, destination, source = np.intersect1d(current_ids, ids, return_indices=True, assume_unique=True)
        present = block["presence"][source]
        return destination[present], source[present]

    @staticmethod
    def _categories(block, spec, source):
        categorical = block["categorical"]
        require(categorical.keys() == spec.categories.keys(), "Historical categorical allowlist differs")
        result = {}
        for name, (low, high) in spec.categories.items():
            values = categorical[name][source]
            require(values.dtype.kind in "iu" and ((low <= values) & (values <= high)).all(),
                    f"Historical category {name} is outside its frozen vocabulary")
            result[name] = values
        return result

    def prepare(self, current: GraphInput, *, restrict_runs=True, reuse_snapshots=True):
        """Align numeric rows, categories and masks. Optional switches support CPU comparison."""
        require(current.contract_sha256 == self.contract.source_sha256, "Current history contract differs")
        identity = current.identity
        axes = {kind: current.graph[kind].global_index.detach().cpu().numpy()
                for kind in self.contract.nodes}
        positions = self.positions(identity.cutoff_minute)
        uses = Counter(key for keys in positions.values() for key in keys)
        cached = {}
        branches = {}
        offsets = {}
        for name, keys in positions.items():
            offsets[name] = torch.tensor([t - identity.cutoff_minute for t, _ in keys], dtype=torch.int64)
            arrays = {}
            for kind, spec in self.contract.nodes.items():
                shape = (len(keys), len(axes[kind]))
                arrays[kind] = (np.zeros((*shape, len(spec.columns)), dtype=np.float32),
                                {key: np.zeros(shape, dtype=np.int64) for key in spec.categories},
                                np.zeros(shape, dtype=np.bool_))
            for step, key in enumerate(keys):
                if key not in cached:
                    snapshot = self.loader.get_node_snapshot(*key, train_run_ids=axes["train_node"] if restrict_runs else None)
                    require((snapshot["cutoff_minute"], snapshot["mode"]) == key, "Historical snapshot key differs")
                    if reuse_snapshots and uses[key] > 1:
                        cached[key] = snapshot
                else:
                    snapshot = cached[key]
                uses[key] -= 1
                if uses[key] == 0:
                    cached.pop(key, None)
                for kind, spec in self.contract.nodes.items():
                    block = snapshot[kind]
                    require(tuple(block["feature_names"]) == spec.columns and block["x"].dtype == np.float32,
                            f"{kind} historical numerical contract differs")
                    destination, source = self._alignment(axes[kind], block)
                    numeric, categories, presence = arrays[kind]
                    numeric[step, destination] = block["x"][source]
                    presence[step, destination] = True
                    for field, values in self._categories(block, spec, source).items():
                        categories[field][step, destination] = values
            branches[name] = {kind: AlignedHistory(torch.from_numpy(numeric),
                                                  {k: torch.from_numpy(v) for k, v in categories.items()},
                                                  torch.from_numpy(presence))
                              for kind, (numeric, categories, presence) in arrays.items()}
        return PreparedHistory(identity, current.contract_sha256,
                               {kind: tuple(map(int, ids)) for kind, ids in axes.items()}, offsets, branches)
