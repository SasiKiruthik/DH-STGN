"""Relation-specific encoders whose rows share the input graph's edge ordering."""

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import HeteroData

from ..data.input_validation import EDGE_WIDTHS, FrozenContract, require


EdgeType = tuple[str, str, str]
EdgeFeatures = dict[EdgeType, Tensor]


class EdgeEncoder(nn.Module):
    def __init__(self, contract: FrozenContract, design: Mapping) -> None:
        super().__init__()
        spec = design["input"]
        widths = {rel: len(block.columns) for rel, block in contract.edges.items()}
        require(widths == EDGE_WIDTHS and {rel[1]: width for rel, width in widths.items()} == spec["edge_widths"],
                "Edge encoder widths differ from the accepted contract")
        self.projections = nn.ModuleDict({rel[1]: nn.Linear(width, spec["edge_dim"]) for rel, width in widths.items()})

    def forward(self, graph: HeteroData) -> EdgeFeatures:
        """Return one encoded row per original edge; indices and sidecars remain on graph."""
        require(set(graph.edge_types) == EDGE_WIDTHS.keys(), "Graph needs all six accepted relations")
        output = {}
        for relation, width in EDGE_WIDTHS.items():
            block = graph[relation]
            projection = self.projections[relation[1]]
            require(block.edge_index.ndim == 2 and block.edge_index.shape[0] == 2
                    and block.edge_index.dtype == torch.int64,
                    f"{relation[1]} requires a [2, E] int64 edge index")
            require(block.edge_attr.shape == (block.edge_index.shape[1], width)
                    and block.edge_attr.dtype == projection.weight.dtype,
                    f"{relation[1]} numerical edge shape or dtype differs")
            output[relation] = F.gelu(projection(block.edge_attr))
        return output
