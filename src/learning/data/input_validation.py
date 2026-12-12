"""Ordered, explicitly allowed inputs from the accepted data-layer contract."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.validation.release import json_read, sha


NODE_WIDTHS = {"train_node": 96, "station_node": 101}
EDGE_WIDTHS = {
    ("station_node", "connected_to", "station_node"): 5,
    ("train_node", "latest_observed_at", "station_node"): 5,
    ("train_node", "scheduled_to_visit", "station_node"): 12,
    ("station_node", "observed_train", "train_node"): 5,
    ("station_node", "scheduled_train", "train_node"): 12,
    ("train_node", "potential_interaction", "train_node"): 12,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def owned(array, dtype):
    return torch.from_numpy(np.array(array, dtype=dtype, order="C", copy=True))


@dataclass(frozen=True)
class BlockSpec:
    columns: tuple
    categories: dict
    validity: tuple
    missing: tuple
    binary: tuple

    def pack(self, block, name, field, count):
        require(tuple(block["feature_names"]) == self.columns, f"{name}: frozen feature order differs")
        array = block[field]
        require(array.shape == (count, len(self.columns)) and array.dtype == np.float32
                and np.isfinite(array).all(), f"{name}: invalid numerical matrix")
        categorical = block["categorical"]
        require(categorical.keys() == self.categories.keys(), f"{name}: categorical allowlist differs")
        validity = block["validity"]
        require(validity.keys() == set(self.validity), f"{name}: validity allowlist differs")
        result = {field: owned(array, np.float32)}
        for key, (low, high) in self.categories.items():
            values = categorical[key]
            require(values.shape == (count,) and values.dtype.kind in "iu"
                    and ((values >= low) & (values <= high)).all(), f"{name}: invalid category {key}")
            result[f"category_{key}"] = owned(values, np.int64)
        missing = self._mask(array, self.missing, name)
        result["missing"] = owned(missing, np.bool_)
        result["binary"] = owned(self._mask(array, self.binary, name), np.bool_)
        masks = []
        for key in self.validity:
            values = validity[key]
            column = self.missing.index(key + "__missing")
            require(values.dtype == np.bool_ and values.shape == (count,)
                    and np.array_equal(values, ~missing[:, column]), f"{name}: invalid mask {key}")
            masks.append(values)
        matrix = np.column_stack(masks) if masks else np.empty((count, 0), dtype=np.bool_)
        result["validity"] = owned(matrix, np.bool_)
        return result

    def _mask(self, array, names, name):
        fields = array[:, [self.columns.index(key) for key in names]]
        require(((fields == 0) | (fields == 1)).all(), f"{name}: nonbinary indicator")
        return fields.astype(np.bool_)


@dataclass(frozen=True)
class FrozenContract:
    nodes: dict
    edges: dict
    partitions: dict
    source_sha256: str

    @classmethod
    def read(cls, root):
        root = Path(root)
        release = json_read(root / "configs/data_layer_release.json")
        require(release["release_identifier"] == "dhstgn-data-rstgcn-v1"
                and release["release_status"] == "accepted_and_frozen", "Expected the accepted data release")
        reference = release["validation_reports"]["model_input_contract.json"]
        path = root / reference["path"]
        require(sha(path) == reference["sha256"], "Frozen feature-order contract hash differs")
        frozen = json_read(path)
        schema_path = "data/graphs/rstgcn_v1/graph_schema.json"
        require(sha(root / schema_path) == release["upstream_metadata_sha256"][schema_path],
                "Frozen graph schema hash differs")
        schema = json_read(root / schema_path)
        nodes = {}
        for kind, width in NODE_WIDTHS.items():
            block = frozen["nodes"][kind]
            spec = schema["nodes"][kind]
            binary = spec["binary"] if kind == "train_node" else (
                spec["frozen_station_inputs"]["binary"] + spec["frozen_calendar_inputs"]["binary"])
            categories = {}
            for key, vocab in block["categories"].items():
                size = vocab["training_classes"]
                require(vocab["unknown_index"] == 0 and set(vocab["frozen_mapping"].values()) == set(range(1, size + 1)),
                        f"{kind}: frozen vocabulary is not contiguous")
                categories[key] = (0, size)
            require(len(block["x_order"]) == width, f"{kind}: frozen width differs")
            nodes[kind] = BlockSpec(tuple(block["x_order"]), categories, tuple(block["validity_masks"]),
                                    tuple(block["missing_indicators"]), tuple(binary))
        edges = {}
        edge_schema = {tuple(spec["relation"]): spec for spec in schema["edges"]}
        for relation, width in EDGE_WIDTHS.items():
            block = frozen["relations"][relation[1]]
            spec = edge_schema[relation]
            require(tuple(block["type"]) == relation and len(block["edge_attr_order"]) == width
                    and set(block["categories"]) == set(spec["categorical_input_allowlist"]),
                    f"{relation}: frozen relation schema differs")
            edges[relation] = BlockSpec(tuple(block["edge_attr_order"]),
                                        {key: (1, 3) for key in block["categories"]},
                                        tuple(block["validity_masks"]), tuple(spec["numeric_missing_indicators"]),
                                        tuple(spec["binary_input_allowlist"]))
        return cls(nodes, edges, frozen["split_boundaries"], reference["sha256"])
