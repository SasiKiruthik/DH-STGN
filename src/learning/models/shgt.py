"""Edge-aware Sparse Heterogeneous Graph Transformer with destination segments."""

from collections.abc import Mapping
import math

import torch
from torch import Tensor, nn
from torch_geometric.data import HeteroData

from ..data.input_validation import EDGE_WIDTHS, NODE_WIDTHS, require
from .edge_encoder import EdgeFeatures
from .input_representation import NodeFeatures


def segment_softmax(logits: Tensor, destination: Tensor, num_nodes: int, eligible: Tensor) -> tuple[Tensor, Tensor]:
    """Normalize [E, heads] logits across eligible incoming edges for each destination."""
    indices = destination.unsqueeze(1).expand_as(logits)
    eligible = eligible.unsqueeze(1)
    scores = logits.masked_fill(~eligible, -torch.inf)
    # A detached shift gives the same softmax derivative and needs no max-reduction backward.
    maxima = logits.new_full((num_nodes, logits.shape[1]), -torch.inf)
    maxima.scatter_reduce_(0, indices, scores.detach(), reduce="amax", include_self=True)
    shift = maxima[destination].masked_fill(~eligible, 0)
    numerators = (scores - shift).exp()
    totals = logits.new_zeros((num_nodes, logits.shape[1]))
    totals.index_add_(0, destination, numerators)
    # Every nonempty segment has an exp(0) term. An empty segment contributes zero.
    return numerators / totals[destination].clamp_min(1), totals[:, 0] > 0


class SHGTLayer(nn.Module):
    """One layer with type-specific residual blocks and relation-specific edge messages."""

    def __init__(self, design: Mapping) -> None:
        super().__init__()
        config = design["shgt"]
        self.hidden = design["hidden_dim"]
        self.heads, self.head_dim = config["heads"], config["head_dim"]
        require(self.heads * self.head_dim == self.hidden, "Attention head widths must tile the latent width")
        self.scale = 1 / math.sqrt(self.head_dim)
        edge_dim = design["input"]["edge_dim"]
        ff = config["feedforward_dim"]
        self.incoming = {kind: tuple(rel for rel in EDGE_WIDTHS if rel[2] == kind) for kind in NODE_WIDTHS}
        self.queries = nn.ModuleDict({kind: nn.Linear(self.hidden, self.hidden, bias=False) for kind in NODE_WIDTHS})
        self.keys = nn.ModuleDict({rel[1]: nn.Linear(self.hidden, self.hidden, bias=False) for rel in EDGE_WIDTHS})
        self.values = nn.ModuleDict({rel[1]: nn.Linear(self.hidden, self.hidden, bias=False) for rel in EDGE_WIDTHS})
        self.edge_scores = nn.ModuleDict({rel[1]: nn.Linear(edge_dim, self.heads, bias=False) for rel in EDGE_WIDTHS})
        self.edge_values = nn.ModuleDict({rel[1]: nn.Linear(edge_dim, self.hidden, bias=False) for rel in EDGE_WIDTHS})
        self.relation_bias = nn.ParameterDict({rel[1]: nn.Parameter(torch.zeros(self.heads)) for rel in EDGE_WIDTHS})
        self.output = nn.ModuleDict({kind: nn.Linear(self.hidden, self.hidden) for kind in NODE_WIDTHS})
        eps = design["layer_norm_epsilon"]
        self.attention_norm = nn.ModuleDict({kind: nn.LayerNorm(self.hidden, eps=eps) for kind in NODE_WIDTHS})
        self.feedforward_norm = nn.ModuleDict({kind: nn.LayerNorm(self.hidden, eps=eps) for kind in NODE_WIDTHS})
        self.feedforward = nn.ModuleDict({
            kind: nn.Sequential(nn.Linear(self.hidden, ff), nn.GELU(), nn.Linear(ff, self.hidden)) for kind in NODE_WIDTHS
        })
        self.attention_dropout = nn.Dropout(design["dropout"])
        self.feedforward_dropout = nn.Dropout(design["dropout"])

    def attention_updates(
        self, nodes: Mapping[str, Tensor], graph: HeteroData, encoded: EdgeFeatures, *, return_weights: bool = False,
    ) -> tuple[NodeFeatures, EdgeFeatures | None]:
        """Return the pre-residual message updates and optional edge-aligned attention weights."""
        updates = {}
        diagnostics = {} if return_weights else None
        for kind, relations in self.incoming.items():
            target = nodes[kind]
            n = target.shape[0]
            aggregate = target.new_zeros((n, self.heads, self.head_dim))
            has_neighbors = graph[kind].presence.new_zeros(n)
            active = [rel for rel in relations if graph[rel].edge_index.shape[1] > 0]
            if active:
                queries = self.queries[kind](target).unflatten(-1, (self.heads, self.head_dim))
                destinations, logits, eligibility = [], [], []
                for rel in active:
                    source, name, _ = rel
                    src, dst = graph[rel].edge_index
                    keys = self.keys[name](nodes[source]).unflatten(-1, (self.heads, self.head_dim))
                    dot = (queries[dst] * keys[src]).sum(dim=-1)
                    logits.append(dot * self.scale + self.edge_scores[name](encoded[rel]) + self.relation_bias[name])
                    destinations.append(dst)
                    eligibility.append(graph[source].presence[src] & graph[kind].presence[dst])
                weights, has_neighbors = segment_softmax(
                    torch.cat(logits), torch.cat(destinations), n, torch.cat(eligibility),
                )
                for rel, alpha in zip(active, weights.split([dst.numel() for dst in destinations]), strict=True):
                    source, name, _ = rel
                    src, dst = graph[rel].edge_index
                    values = self.values[name](nodes[source]).unflatten(-1, (self.heads, self.head_dim))
                    messages = values[src] + self.edge_values[name](encoded[rel]).unflatten(-1, (self.heads, self.head_dim))
                    aggregate.index_add_(0, dst, alpha.unsqueeze(-1) * messages)
                    if diagnostics is not None:
                        diagnostics[rel] = alpha
            updates[kind] = self.output[kind](aggregate.flatten(1)).masked_fill(~has_neighbors.unsqueeze(-1), 0)
            if diagnostics is not None:
                for rel in relations:
                    if rel not in diagnostics:
                        diagnostics[rel] = target.new_empty((0, self.heads))
        return updates, diagnostics

    def forward(self, nodes: Mapping[str, Tensor], graph: HeteroData, encoded: EdgeFeatures) -> NodeFeatures:
        updates, _ = self.attention_updates(nodes, graph, encoded)
        result = {}
        for kind, previous in nodes.items():
            state = self.attention_norm[kind](previous + self.attention_dropout(updates[kind]))
            out = self.feedforward_norm[kind](state + self.feedforward_dropout(self.feedforward[kind](state)))
            result[kind] = out.masked_fill(~graph[kind].presence.unsqueeze(-1), 0)
        return result
