"""Production input, edge encoding and two-layer spatial encoder."""

from collections.abc import Mapping
from pathlib import Path

from torch import nn
from torch_geometric.data import HeteroData
import yaml

from ..data.input_validation import FrozenContract, require
from ..data.tensor_adapter import GraphInput
from .edge_encoder import EdgeEncoder, EdgeFeatures
from .input_representation import InputRepresentation, NodeFeatures
from .shgt import SHGTLayer


class SpatialEncoder(nn.Module):
    """Return train and station embeddings in the original graph-store row order."""

    def __init__(self, contract: FrozenContract, design: Mapping) -> None:
        super().__init__()
        require(design["shgt"]["layers"] == 2, "The accepted spatial encoder has two independent layers")
        self.input_representation = InputRepresentation(contract, design)
        self.edge_encoder = EdgeEncoder(contract, design)
        self.layers = nn.ModuleList(SHGTLayer(design) for _ in range(design["shgt"]["layers"]))

    @classmethod
    def from_release(cls, root: Path) -> "SpatialEncoder":
        """Construct with the accepted Task 7 configuration and frozen data contract."""
        design = yaml.safe_load((root / "configs/model_design.yaml").read_text(encoding="utf-8"))
        return cls(FrozenContract.read(root), design)

    def forward(self, inputs: GraphInput | HeteroData) -> NodeFeatures:
        nodes = self.input_representation(inputs)
        graph = inputs.graph if isinstance(inputs, GraphInput) else inputs
        return self.encode_projected(graph, nodes)

    def encode_projected(
        self, graph: HeteroData, nodes: NodeFeatures, *, encoded: EdgeFeatures | None = None,
    ) -> NodeFeatures:
        """Apply the spatial layers to ordered rows from the shared input projection."""
        edges = self.edge_encoder(graph) if encoded is None else encoded
        for layer in self.layers:
            nodes = layer(nodes, graph, edges)
        return nodes
