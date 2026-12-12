"""Batch independent snapshots and remap supervision references explicitly."""

from dataclasses import dataclass, replace
from itertools import accumulate
from copy import copy

import torch
from torch_geometric.data import Batch

from .device_utils import resolve_device
from .input_validation import require
from .supervision_adapter import ForecastQueries, Supervision, TensorRows
from .tensor_adapter import GraphInput


@dataclass(frozen=True)
class GraphSample:
    inputs: GraphInput
    queries: ForecastQueries | None = None
    supervision: Supervision | None = None

    def to(self, device):
        device = resolve_device(device)
        return GraphSample(self.inputs.to(device), self.queries.to(device) if self.queries is not None else None,
                           self.supervision.to(device) if self.supervision is not None else None)


@dataclass(frozen=True)
class GraphBatch:
    graph: Batch
    identities: tuple
    queries: TensorRows | None
    supervision: Supervision | None

    def to(self, device):
        device = resolve_device(device)
        return replace(self, graph=copy(self.graph).to(device),
                       queries=self.queries.to(device) if self.queries is not None else None,
                       supervision=self.supervision.to(device) if self.supervision is not None else None)


def _offsets(counts):
    return list(accumulate(counts, initial=0))[:-1]


def _merge(tables, offsets):
    present = [(i, table) for i, table in enumerate(tables) if table is not None]
    if not present:
        return None
    prototype = present[0][1]
    tensors = {}
    for key in prototype.tensors:
        shifts = offsets.get(key)
        values = [table[key] if shifts is None else table[key] + shifts[i] for i, table in present]
        tensors[key] = torch.cat(values)
    anchor = next(iter(tensors.values()))
    tensors["sample_index"] = torch.cat([anchor.new_full((len(table),), i, dtype=torch.int64) for i, table in present])
    metadata = {key: tuple(value for _, table in present for value in table.metadata[key]) for key in prototype.metadata}
    return TensorRows(tensors, metadata)


def batch_samples(samples):
    samples = tuple(samples)
    require(bool(samples), "At least one graph sample is required")
    identities = tuple(sample.inputs.identity for sample in samples)
    require(len({sample.inputs.contract_sha256 for sample in samples}) == 1, "Cannot mix graph input contracts")
    graphs = [sample.inputs.graph for sample in samples]
    for sample in samples:
        if sample.queries is not None:
            require(sample.queries.identity == sample.inputs.identity, "Forecast queries belong to a different graph")
        if sample.supervision is not None:
            require(sample.queries is not None and torch.equal(sample.queries.rows["sample_id"],
                                                              sample.supervision.train["sample_id"]),
                    "Train supervision does not match issued query order")
    if any(sample.supervision is not None for sample in samples):
        require(len({identity.split for identity in identities}) == 1, "Cannot mix chronological splits in supervised batches")
    runs = _offsets(g["train_node"].num_nodes for g in graphs)
    stations = _offsets(g["station_node"].num_nodes for g in graphs)
    queries = _merge([sample.queries.rows if sample.queries is not None else None for sample in samples],
                     {"run_local_index": runs, "station_local_index": stations})
    supervision = None
    if any(sample.supervision is not None for sample in samples):
        tables = {name: [getattr(sample.supervision, name) if sample.supervision is not None else None for sample in samples]
                  for name in ("train", "station", "groups", "members")}
        train_offsets = _offsets(len(table) if table is not None else 0 for table in tables["train"])
        station_offsets = _offsets(len(table) if table is not None else 0 for table in tables["station"])
        group_offsets = _offsets(len(table) if table is not None else 0 for table in tables["groups"])
        train = _merge(tables["train"], {})
        query_offsets = _offsets(len(sample.queries.rows) if sample.queries is not None else 0 for sample in samples)
        train.tensors["query_index"] = torch.cat([
            table["sample_id"].new_tensor(range(query_offsets[i], query_offsets[i] + len(table)))
            for i, table in enumerate(tables["train"]) if table is not None
        ])
        supervision = Supervision(train, _merge(tables["station"], {"station_local_index": stations}),
                                  _merge(tables["groups"], {"station_target_index": station_offsets}),
                                  _merge(tables["members"], {"group_index": group_offsets, "train_target_index": train_offsets}))
    return GraphBatch(Batch.from_data_list(graphs), identities, queries, supervision)
