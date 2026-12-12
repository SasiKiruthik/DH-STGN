"""Shared current and historical node projection for the accepted input contract."""

from collections.abc import Mapping
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import HeteroData

from ..data.input_validation import FrozenContract, NODE_WIDTHS, require
from ..data.tensor_adapter import GraphInput


CATEGORY_ORDER = {
    "train_node": ("train_service_category", "current_station_category"),
    "station_node": ("station_code", "station_zone", "day_of_week", "hour_of_day"),
}
NodeFeatures = dict[str, Tensor]


class InputRepresentation(nn.Module):
    """Project approved numerical and categorical inputs in their frozen order."""

    def __init__(self, contract: FrozenContract, design: Mapping) -> None:
        super().__init__()
        self.contract_sha256 = contract.source_sha256
        spec = design["input"]
        require(spec["node_widths"] == NODE_WIDTHS and set(contract.nodes) == NODE_WIDTHS.keys(),
                "Node input inventory differs from the accepted contract")
        require(spec["unknown_category_index"] == 0, "The frozen unknown category is zero")
        self.categorical = nn.ModuleDict()
        for kind, names in CATEGORY_ORDER.items():
            accepted = contract.nodes[kind].categories
            require(set(names) == accepted.keys() and len(contract.nodes[kind].columns) == NODE_WIDTHS[kind],
                    f"{kind} fields differ from the accepted contract")
            for name in names:
                table = spec["embeddings"][name]
                require(accepted[name] == (0, table["rows"] - 1), f"{name} vocabulary differs from the freeze")
                embedding = nn.Embedding(table["rows"], table["width"])
                with torch.no_grad():
                    embedding.weight[0].zero_()
                self.categorical[name] = embedding

        types = spec["embeddings"]["node_type"]
        elapsed = spec["elapsed_time_embedding"]
        require(types["rows"] == len(NODE_WIDTHS) and elapsed["input_dim"] == 3, "Position or node type shape differs")
        self.node_type = nn.Embedding(types["rows"], types["width"])
        self.elapsed_affine = nn.Linear(elapsed["input_dim"], elapsed["output_dim"])
        self.period_minutes = elapsed["period_minutes"]
        self.log_denominator = math.log1p(elapsed["log_scale_minutes"])
        self.type_indices = {kind: i for i, kind in enumerate(CATEGORY_ORDER)}
        hidden = design["hidden_dim"]
        self.projections = nn.ModuleDict()
        self.norms = nn.ModuleDict()
        for kind, names in CATEGORY_ORDER.items():
            width = (NODE_WIDTHS[kind] + types["width"] + elapsed["output_dim"]
                     + sum(self.categorical[name].embedding_dim for name in names))
            require(width == spec["projection_widths"][kind], f"{kind} concatenation width differs")
            self.projections[kind] = nn.Linear(width, hidden)
            self.norms[kind] = nn.LayerNorm(hidden, eps=design["layer_norm_epsilon"])

    def _elapsed(self, minutes: Tensor) -> Tensor:
        lag = minutes.to(dtype=self.elapsed_affine.weight.dtype)
        angle = 2 * math.pi * lag / self.period_minutes
        values = torch.stack((angle.sin(), angle.cos(), lag.log1p() / self.log_denominator), dim=-1)
        return self.elapsed_affine(values)

    def _project(
        self, kind: str, numeric: Tensor, categories: Mapping[str, Tensor], presence: Tensor, elapsed: Tensor,
    ) -> Tensor:
        rows = numeric.shape[:-1]
        require(numeric.shape[-1:] == (NODE_WIDTHS[kind],) and numeric.dtype == self.projections[kind].weight.dtype,
                f"{kind} numerical inputs have an incompatible width or dtype")
        require(presence.shape == rows and presence.dtype == torch.bool, f"{kind} presence must match the node axes")
        names = CATEGORY_ORDER[kind]
        require(categories.keys() == set(names), f"{kind} categories differ from the input allowlist")
        categorical = []
        for name in names:
            indices = categories[name]
            require(indices.shape == rows and indices.dtype == torch.int64, f"{name} requires an index per input row")
            categorical.append(self.categorical[name](indices))
        types = self.node_type.weight[self.type_indices[kind]].expand(*rows, -1)
        positions = elapsed.unsqueeze(-2).expand(*rows, -1)
        joined = torch.cat((numeric, *categorical, types, positions), dim=-1)
        values = self.norms[kind](F.gelu(self.projections[kind](joined)))
        return values.masked_fill(~presence.unsqueeze(-1), 0)

    def _snapshot(self, graph: HeteroData, elapsed: Tensor) -> NodeFeatures:
        require(set(graph.node_types) == NODE_WIDTHS.keys(), "Graph needs both accepted node stores")
        result = {}
        for kind, names in CATEGORY_ORDER.items():
            block = graph[kind]
            require(block.x.ndim == 2, f"{kind} graph inputs require node and feature axes")
            result[kind] = self._project(kind, block.x, {k: block[f"category_{k}"] for k in names},
                                         block.presence, elapsed)
        return result

    def forward(self, inputs: GraphInput | HeteroData) -> NodeFeatures:
        """Project a current graph (including an independent batch) at elapsed minute zero."""
        if isinstance(inputs, GraphInput):
            require(inputs.contract_sha256 == self.contract_sha256, "Graph input contract differs")
            inputs = inputs.graph
        elapsed = self._elapsed(self.elapsed_affine.weight.new_zeros(()))
        return self._snapshot(inputs, elapsed)

    def project_snapshot(self, snapshot: GraphInput, *, issue_minute: int) -> NodeFeatures:
        """Project one strictly earlier snapshot using only its own category stores."""
        require(snapshot.contract_sha256 == self.contract_sha256, "Historical graph input contract differs")
        lag = issue_minute - snapshot.identity.cutoff_minute
        require(lag > 0, "Historical snapshot must strictly precede its issue cutoff")
        elapsed = self._elapsed(self.elapsed_affine.weight.new_tensor(lag))
        return self._snapshot(snapshot.graph, elapsed)

    def project_history(
        self, kind: str, numeric: Tensor, categories: Mapping[str, Tensor], presence: Tensor, offsets: Tensor,
    ) -> Tensor:
        """Project aligned [time, node, feature] rows with categories from those same snapshots.

        Callers align IDs and categories and can restrict the node axis to current IDs.
        Offsets are strictly earlier, increasing int64 minutes relative to the issue.
        """
        require(kind in NODE_WIDTHS and numeric.ndim == 3, "History must have time, node and feature axes")
        require(offsets.dtype == torch.int64 and offsets.shape == numeric.shape[:1]
                and bool((offsets < 0).all()) and bool((offsets[1:] > offsets[:-1]).all()),
                "Historical offsets must be int64, increasing and strictly before the issue")
        return self._project(kind, numeric, categories, presence, self._elapsed(-offsets))
