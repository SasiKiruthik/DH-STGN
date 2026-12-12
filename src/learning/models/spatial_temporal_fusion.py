"""Task 10 feature-wise fusion of ordered spatial and temporal node rows."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..data.batching import GraphBatch
from ..data.input_validation import NODE_WIDTHS, require
from ..data.tensor_adapter import GraphInput
from .edge_encoder import EdgeFeatures
from .input_representation import NodeFeatures
from .spatial_encoder import SpatialEncoder
from .temporal_encoder import TemporalEncoder
from .temporal_history import PreparedHistory


@dataclass(frozen=True)
class GateStatistics:
    present_rows: int
    mean: Tensor | None
    low_fraction: Tensor | None
    high_fraction: Tensor | None


class SpatialTemporalFusion(nn.Module):
    """Fuse aligned rows with a separate feature-wise gate for each node type."""

    def __init__(self, design):
        super().__init__()
        self.hidden = design["hidden_dim"]
        self.gates = nn.ModuleDict({kind: nn.Linear(2 * self.hidden, self.hidden) for kind in NODE_WIDTHS})
        self.norms = nn.ModuleDict({
            kind: nn.LayerNorm(self.hidden, eps=design["layer_norm_epsilon"]) for kind in NODE_WIDTHS
        })
        for gate in self.gates.values():
            nn.init.zeros_(gate.bias)

    def forward(self, spatial: NodeFeatures, temporal: NodeFeatures, *,
                spatial_inputs: GraphInput | GraphBatch, temporal_inputs: GraphInput | GraphBatch,
                diagnostics: bool = False):
        """Bind each encoder output to its source graph and verify row and batch alignment.

        Gate diagnostics are detached scalar summaries over present rows. An empty type
        has no gate mean or saturation fraction.
        """
        spatial_graph, temporal_graph = spatial_inputs.graph, temporal_inputs.graph
        require(spatial.keys() == temporal.keys() == NODE_WIDTHS.keys()
                and set(spatial_graph.node_types) == set(temporal_graph.node_types) == NODE_WIDTHS.keys(),
                "Fusion requires the accepted train and station node types")
        batched = isinstance(spatial_inputs, GraphBatch)
        require(batched == isinstance(temporal_inputs, GraphBatch), "Fusion inputs differ in batching")
        if spatial_inputs is not temporal_inputs:
            if batched:
                require(spatial_inputs.identities == temporal_inputs.identities, "Fusion batch sample identities differ")
            else:
                require(spatial_inputs.identity == temporal_inputs.identity
                        and spatial_inputs.contract_sha256 == temporal_inputs.contract_sha256,
                        "Fusion snapshot identity or input contract differs")

        fused, stats = {}, {}
        for kind, gate in self.gates.items():
            left, right = spatial[kind], temporal[kind]
            source, target = spatial_graph[kind], temporal_graph[kind]
            presence = source.presence
            require(left.shape == right.shape == (source.num_nodes, self.hidden)
                    and source.num_nodes == target.num_nodes, f"{kind}: incompatible fusion shapes")
            require(left.device == right.device == presence.device == target.presence.device == gate.weight.device,
                    f"{kind}: fusion inputs and parameters must share a device")
            require(left.is_floating_point() and left.dtype == right.dtype == gate.weight.dtype,
                    f"{kind}: incompatible fusion floating-point dtype")
            require(presence.dtype == target.presence.dtype == torch.bool
                    and presence.shape == target.presence.shape == left.shape[:1], f"{kind}: invalid fusion presence mask")
            if spatial_graph is not temporal_graph:
                require(torch.equal(source.global_index, target.global_index)
                        and torch.equal(presence, target.presence)
                        and (not batched or torch.equal(source.ptr, target.ptr)),
                        f"{kind}: fusion row identities, masks or batch boundaries differ")

            gamma = gate(torch.cat((left, right), dim=-1)).sigmoid()
            mixed = gamma * left + (1 - gamma) * right
            fused[kind] = self.norms[kind](mixed).masked_fill(~presence.unsqueeze(-1), 0)
            if diagnostics:
                valid = gamma.detach()[presence]
                stats[kind] = GateStatistics(len(valid), valid.mean(), (valid <= .01).float().mean(),
                                             (valid >= .99).float().mean()) if len(valid) else GateStatistics(0, None, None, None)
        return (fused, stats) if diagnostics else fused


class SpatialTemporalEncoder(nn.Module):
    """Run the accepted encoders and stop at the Task 10 fused node rows."""

    def __init__(self, contract, design):
        super().__init__()
        self.spatial = SpatialEncoder(contract, design)
        self.temporal = TemporalEncoder(design)
        self.fusion = SpatialTemporalFusion(design)

    def encode(self, inputs: GraphInput | GraphBatch, history: PreparedHistory | tuple[PreparedHistory, ...],
               *, encoded: EdgeFeatures | None = None):
        """Produce ordered spatial and temporal rows with one current projection."""
        projector = self.spatial.input_representation
        current = projector(inputs.graph if isinstance(inputs, GraphBatch) else inputs)
        spatial = self.spatial.encode_projected(inputs.graph, current, encoded=encoded)
        temporal = self.temporal.encode_projected(inputs, history, projector, current=current)
        return spatial, temporal

    def forward(self, inputs: GraphInput | GraphBatch, history: PreparedHistory | tuple[PreparedHistory, ...], *,
                diagnostics: bool = False):
        spatial, temporal = self.encode(inputs, history)
        return self.fusion(spatial, temporal, spatial_inputs=inputs, temporal_inputs=inputs, diagnostics=diagnostics)
