"""Task 11 simultaneous, sparse exchange between trains and stations."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch_geometric.data import HeteroData

from ..data.batching import GraphBatch
from ..data.input_validation import NODE_WIDTHS, require
from ..data.tensor_adapter import GraphInput
from .edge_encoder import EdgeFeatures, EdgeType
from .input_representation import NodeFeatures
from .shgt import segment_softmax
from .spatial_temporal_fusion import GateStatistics, SpatialTemporalEncoder
from .temporal_history import PreparedHistory


BOTTOM_UP = (("train_node", "latest_observed_at", "station_node"),
             ("train_node", "scheduled_to_visit", "station_node"))
TOP_DOWN = (("station_node", "observed_train", "train_node"),
            ("station_node", "scheduled_train", "train_node"))
HIERARCHICAL_RELATIONS = (*BOTTOM_UP, *TOP_DOWN)
SCHEDULED = {BOTTOM_UP[1], TOP_DOWN[1]}
CurrentGraph = GraphInput | GraphBatch


@dataclass(frozen=True)
class DirectionDiagnostics:
    incoming_counts: Tensor
    attention_sums: Tensor
    attention_by_relation: dict[EdgeType, Tensor]
    attention_weights: EdgeFeatures
    eligible_edges: dict[EdgeType, int]
    projected_value_rows: dict[EdgeType, int]
    gate: GateStatistics

    @property
    def coverage(self):
        return self.incoming_counts > 0


class HierarchicalDirection(nn.Module):
    """Aggregate the two incoming relations of one cross-level direction."""

    def __init__(self, relations: tuple[EdgeType, EdgeType], hidden: int, attention: int, edge_dim: int, eps: float):
        super().__init__()
        self.relations = relations
        self.source_kind, _, self.target_kind = relations[0]
        self.source_projection = nn.Linear(hidden, attention, bias=False)
        self.target_projection = nn.Linear(hidden, attention, bias=False)
        self.edge_projections = nn.ModuleDict({rel[1]: nn.Linear(edge_dim, attention, bias=False) for rel in relations})
        self.value_projections = nn.ModuleDict({rel[1]: nn.Linear(hidden, hidden, bias=False) for rel in relations})
        self.scorer = nn.Linear(attention, 1, bias=False)
        self.relation_bias = nn.ParameterDict({rel[1]: nn.Parameter(torch.zeros(())) for rel in relations})
        self.gate = nn.Linear(2 * hidden, hidden)
        self.norm = nn.LayerNorm(hidden, eps=eps)

    def forward(self, fused: NodeFeatures, graph: HeteroData, encoded: EdgeFeatures, *,
                enabled: bool, diagnostics: bool):
        source, target = fused[self.source_kind], fused[self.target_kind]
        source_presence, target_presence = graph[self.source_kind].presence, graph[self.target_kind].presence
        present_target = target.masked_fill(~target_presence.unsqueeze(1), 0)
        active = {}
        if enabled:
            for rel in self.relations:
                src, dst = graph[rel].edge_index
                positions = torch.where(source_presence[src] & target_presence[dst])[0]
                if positions.numel():
                    active[rel] = (positions, src[positions], dst[positions])

        # Coverage follows eligible edge instances, including those whose values cancel.
        extra = self._empty_diagnostics(graph, target) if diagnostics else None
        if not active:
            return present_target, extra
        source_terms = self.source_projection(source)
        target_terms = self.target_projection(target)
        destinations, logits = [], []
        for rel, (positions, src, dst) in active.items():
            name = rel[1]
            edge_terms = self.edge_projections[name](encoded[rel][positions])
            combined = (source_terms[src] + target_terms[dst] + edge_terms).tanh()
            logits.append(self.scorer(combined) + self.relation_bias[name])
            destinations.append(dst)
        destination = torch.cat(destinations)
        alpha, covered = segment_softmax(torch.cat(logits), destination, len(target),
                                         torch.ones_like(destination, dtype=torch.bool))
        aggregate = torch.zeros_like(target)
        weights = alpha.squeeze(1).split([len(dst) for dst in destinations])
        for (rel, (positions, src, dst)), relation_alpha in zip(active.items(), weights, strict=True):
            unique_src, inverse = torch.unique(src, return_inverse=True)
            value = self.value_projections[rel[1]](source[unique_src])[inverse]
            aggregate.index_add_(0, dst, relation_alpha.unsqueeze(1) * value)
            if extra is not None:
                extra.attention_weights[rel][positions] = relation_alpha.detach()
                extra.attention_by_relation[rel].index_add_(0, dst, relation_alpha.detach())
                extra.eligible_edges[rel] = positions.numel()
                extra.projected_value_rows[rel] = unique_src.numel()

        rows = torch.where(covered)[0]
        previous, message = target[rows], aggregate[rows]
        gate = self.gate(torch.cat((previous, message), dim=1)).sigmoid()
        enriched = present_target.index_copy(0, rows, self.norm(previous + gate * message))
        if extra is not None:
            values = gate.detach()
            extra = DirectionDiagnostics(
                torch.bincount(destination, minlength=len(target)),
                sum(extra.attention_by_relation.values()),
                extra.attention_by_relation, extra.attention_weights,
                extra.eligible_edges, extra.projected_value_rows,
                GateStatistics(len(rows), values.mean(), (values <= .01).float().mean(), (values >= .99).float().mean()),
            )
        return enriched, extra

    def _empty_diagnostics(self, graph, target):
        return DirectionDiagnostics(
            graph[self.target_kind].global_index.new_zeros(len(target)), target.new_zeros(len(target)),
            {rel: target.new_zeros(len(target)) for rel in self.relations},
            {rel: target.new_zeros(graph[rel].edge_index.shape[1]) for rel in self.relations},
            dict.fromkeys(self.relations, 0), dict.fromkeys(self.relations, 0),
            GateStatistics(0, None, None, None),
        )


class HierarchicalFusion(nn.Module):
    """Apply both directions to the original ordered Task 10 rows."""

    def __init__(self, design):
        super().__init__()
        spec = design["hierarchical_fusion"]
        require(spec["update"] == "simultaneous"
                and tuple(spec["bottom_up"]) == tuple(rel[1] for rel in BOTTOM_UP)
                and tuple(spec["top_down"]) == tuple(rel[1] for rel in TOP_DOWN),
                "Hierarchical relation inventory or update timing differs from the accepted design")
        self.hidden, self.edge_dim = design["hidden_dim"], design["input"]["edge_dim"]
        self.bottom_up = HierarchicalDirection(BOTTOM_UP, self.hidden, spec["attention_dim"],
                                              self.edge_dim, design["layer_norm_epsilon"])
        self.top_down = HierarchicalDirection(TOP_DOWN, self.hidden, spec["attention_dim"],
                                              self.edge_dim, design["layer_norm_epsilon"])

    @staticmethod
    def _check_source(inputs: CurrentGraph, origin: CurrentGraph | None, *, edge_rows: bool):
        if origin is None or origin is inputs:
            return
        batched = isinstance(inputs, GraphBatch)
        require(batched == isinstance(origin, GraphBatch), "Hierarchical input batching differs")
        if batched:
            require(inputs.identities == origin.identities, "Hierarchical batch sample identities differ")
        else:
            require(inputs.identity == origin.identity and inputs.contract_sha256 == origin.contract_sha256,
                    "Hierarchical snapshot identity or input contract differs")
        graph, other = inputs.graph, origin.graph
        for kind in NODE_WIDTHS:
            require(torch.equal(graph[kind].global_index, other[kind].global_index)
                    and torch.equal(graph[kind].presence, other[kind].presence)
                    and (not batched or torch.equal(graph[kind].ptr, other[kind].ptr)),
                    f"{kind}: hierarchical node order, presence or batch boundaries differ")
        if edge_rows:
            for rel in HIERARCHICAL_RELATIONS:
                require(torch.equal(graph[rel].edge_index, other[rel].edge_index)
                        and torch.equal(graph[rel].edge_attr, other[rel].edge_attr)
                        and (rel not in SCHEDULED or torch.equal(graph[rel].scheduled_visit_id, other[rel].scheduled_visit_id)),
                        f"{rel[1]}: hierarchical edge order, attributes or visit identities differ")

    def forward(self, fused: NodeFeatures, inputs: CurrentGraph, encoded: EdgeFeatures, *,
                fused_inputs: CurrentGraph | None = None, edge_inputs: CurrentGraph | None = None,
                bottom_up: bool = True, top_down: bool = True, diagnostics: bool = False):
        """Treat tensors as ordered on `inputs` unless a separate source is supplied."""
        graph = inputs.graph
        require(set(graph.node_types) == fused.keys() == NODE_WIDTHS.keys(), "Hierarchical node types differ")
        require(set(HIERARCHICAL_RELATIONS) <= set(graph.edge_types)
                and set(HIERARCHICAL_RELATIONS) <= encoded.keys() <= set(graph.edge_types),
                "Hierarchical relation inventory differs")
        self._check_source(inputs, fused_inputs, edge_rows=False)
        self._check_source(inputs, edge_inputs, edge_rows=True)
        params = self.bottom_up.source_projection.weight
        for kind, values in fused.items():
            block = graph[kind]
            require(values.shape == (block.num_nodes, self.hidden)
                    and block.presence.shape == block.global_index.shape == (block.num_nodes,)
                    and block.presence.dtype == torch.bool and block.global_index.dtype == torch.int64,
                    f"{kind}: incompatible hierarchical node rows or presence mask")
            require(values.dtype == params.dtype and values.device == block.presence.device == params.device,
                    f"{kind}: incompatible hierarchical node dtype or device")
        for rel in HIERARCHICAL_RELATIONS:
            source, name, target = rel
            block = graph[rel]
            index, edges = block.edge_index, encoded[rel]
            require(index.ndim == 2 and index.shape[0] == 2 and index.dtype == torch.int64
                    and edges.shape == (index.shape[1], self.edge_dim),
                    f"{name}: incompatible hierarchical edge rows")
            require(edges.dtype == params.dtype and index.device == edges.device == params.device,
                    f"{name}: incompatible hierarchical edge dtype or device")
            src, dst = index
            require(bool((src >= 0).all() & (dst >= 0).all()
                         & (src < graph[source].num_nodes).all() & (dst < graph[target].num_nodes).all()),
                    f"{name}: hierarchical edge endpoints out of bounds")
            if rel in SCHEDULED:
                visits = block.scheduled_visit_id
                require(visits.shape == src.shape and visits.dtype == torch.int64 and visits.device == index.device,
                        f"{name}: scheduled visit identities do not align")
            if isinstance(inputs, GraphBatch):
                require(torch.equal(graph[source].batch[src], graph[target].batch[dst]),
                        f"{name}: hierarchical edge crosses batch samples")

        station, bottom = self.bottom_up(fused, graph, encoded, enabled=bottom_up, diagnostics=diagnostics)
        train, top = self.top_down(fused, graph, encoded, enabled=top_down, diagnostics=diagnostics)
        enriched = {"train_node": train, "station_node": station}
        return (enriched, {"bottom_up": bottom, "top_down": top}) if diagnostics else enriched


class HierarchicalEncoder(nn.Module):
    """Integrate the accepted encoder with the two simultaneous exchanges."""

    def __init__(self, contract, design):
        super().__init__()
        self.spatial_temporal = SpatialTemporalEncoder(contract, design)
        self.hierarchy = HierarchicalFusion(design)

    def encode(self, inputs: CurrentGraph, history: PreparedHistory | tuple[PreparedHistory, ...]):
        """Return Task 10 rows and the same edge embeddings supplied to SHGT."""
        encoder = self.spatial_temporal
        encoded = encoder.spatial.edge_encoder(inputs.graph)
        spatial, temporal = encoder.encode(inputs, history, encoded=encoded)
        fused = encoder.fusion(spatial, temporal, spatial_inputs=inputs, temporal_inputs=inputs)
        return fused, encoded

    def forward(self, inputs: CurrentGraph, history: PreparedHistory | tuple[PreparedHistory, ...], *,
                bottom_up: bool = True, top_down: bool = True, diagnostics: bool = False):
        fused, encoded = self.encode(inputs, history)
        return self.hierarchy(fused, inputs, encoded, bottom_up=bottom_up, top_down=top_down,
                              diagnostics=diagnostics)
