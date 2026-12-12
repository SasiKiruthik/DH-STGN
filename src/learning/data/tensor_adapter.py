"""Read-only conversion of one frozen snapshot to PyG."""

from copy import copy
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

import numpy as np
from torch_geometric.data import HeteroData

from .device_utils import resolve_device
from .input_validation import FrozenContract, owned, require


class RailwayHeteroData(HeteroData):
    """Only relation endpoints index concatenated node tables."""

    def __inc__(self, key, value, store=None, *args, **kwargs):
        if key == "edge_index":
            source, _, destination = store._key
            return value.new_tensor([[self[source].num_nodes], [self[destination].num_nodes]])
        return 0

    def __cat_dim__(self, key, value, store=None, *args, **kwargs):
        return -1 if key == "edge_index" else 0


@dataclass(frozen=True)
class SnapshotIdentity:
    cutoff: object
    cutoff_minute: int
    family: str
    split: str
    identities: dict
    global_to_local: dict
    train_services: tuple


@dataclass(frozen=True)
class GraphInput:
    graph: RailwayHeteroData
    identity: SnapshotIdentity
    contract_sha256: str

    def to(self, device):
        return replace(self, graph=copy(self.graph).to(resolve_device(device)))


class TensorAdapter:
    def __init__(self, contract, services_by_run=None):
        self.contract = contract
        self.services_by_run = services_by_run

    @classmethod
    def from_loader(cls, loader):
        services = {key: (service, number) for key, service, number in
                    loader.runs.select("run_index", "service_index", "train_number").iter_rows()}
        return cls(FrozenContract.read(loader.root), services)

    def prepare(self, snapshot):
        minute = snapshot["cutoff_minute"]
        cutoff = snapshot["cutoff"]
        partitions = self.contract.partitions
        split = next((name for name, (start, end) in partitions.items()
                      if datetime.fromisoformat(start) <= cutoff < datetime.fromisoformat(end)), None)
        origin = datetime.fromisoformat(partitions["context"][0])
        mode = snapshot["mode"]
        require(split is not None and cutoff == origin + timedelta(minutes=int(minute))
                and (mode == "event_driven" or mode == "hourly_joint" and minute % 60 == 0),
                "Invalid snapshot cutoff or mode")
        require(set(snapshot["relations"]) == self.contract.edges.keys(), "Frozen relation inventory differs")
        stores, identities, mappings = {}, {}, {}
        for kind, spec in self.contract.nodes.items():
            block = snapshot[kind]
            global_keys = block["global_index"]
            count = len(global_keys)
            identity = tuple(block["identity"])
            mapping = {int(key): i for i, key in enumerate(global_keys)}
            presence = block["presence"]
            require(global_keys.shape == (count,) and global_keys.dtype.kind in "iu" and (global_keys >= 0).all()
                    and len(mapping) == len(set(identity)) == len(identity) == count
                    and mapping == snapshot["global_to_local"][kind], f"{kind}: invalid identity mapping")
            require(presence.shape == (count,) and presence.dtype == np.bool_, f"{kind}: invalid presence mask")
            stores[kind] = spec.pack(block, kind, "x", count)
            stores[kind].update(num_nodes=count, global_index=owned(global_keys, np.int64),
                                local_index=owned(np.arange(count), np.int64), presence=owned(presence, np.bool_))
            identities[kind], mappings[kind] = identity, mapping
        train_services = tuple(run.split("/", 1)[0] for run in identities["train_node"])
        if self.services_by_run is not None:
            services = [self.services_by_run[key] for key in mappings["train_node"]]
            require(tuple(number for _, number in services) == train_services, "Train run and service identities differ")
            stores["train_node"]["service_index"] = owned([key for key, _ in services], np.int64)
        for relation, spec in self.contract.edges.items():
            block = snapshot["relations"][relation]
            index = block["edge_index"]
            source, name, destination = relation
            require(index.ndim == 2 and index.shape[0] == 2 and index.dtype == np.int64,
                    f"{name}: invalid edge index shape or dtype")
            require((index >= 0).all() and (index[0] < stores[source]["num_nodes"]).all()
                    and (index[1] < stores[destination]["num_nodes"]).all(), f"{name}: edge endpoint out of range")
            count = index.shape[1]
            store = spec.pack(block, name, "edge_attr", count)
            store["edge_index"] = owned(index, np.int64)
            if name in ("scheduled_to_visit", "scheduled_train"):
                visits = block["audit"]["scheduled_visit_id"]
                require(visits.shape == (count,) and visits.dtype.kind in "iu" and (visits > 0).all(),
                        f"{name}: invalid scheduled visit identity")
                store["scheduled_visit_id"] = owned(visits, np.int64)
            stores[relation] = store
        metadata = SnapshotIdentity(cutoff, minute, mode, split, identities, mappings, train_services)
        return stores, metadata

    def build(self, prepared):
        stores, metadata = prepared
        graph = RailwayHeteroData()
        for key, values in stores.items():
            graph[key].update(values)
        return GraphInput(graph, metadata, self.contract.source_sha256)

    def convert(self, snapshot):
        return self.build(self.prepare(snapshot))
