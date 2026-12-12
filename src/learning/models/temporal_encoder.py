"""Combine the four approved histories into ordered train and station embeddings."""

from dataclasses import dataclass

import torch
from torch import nn

from ..data.batching import GraphBatch
from ..data.input_validation import NODE_WIDTHS, require
from ..data.tensor_adapter import GraphInput
from .event_temporal_encoder import EventTemporalEncoder
from .gd_tcn import GatedTemporalBranch
from .input_representation import InputRepresentation
from .temporal_history import BRANCHES, REGULAR_BRANCHES, PreparedHistory


@dataclass(frozen=True)
class BranchDiagnostics:
    availability: torch.Tensor
    weights: torch.Tensor


class MaskedBranchFusion(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.scorer = nn.ModuleList(nn.Linear(hidden, 1) for _ in BRANCHES)

    def forward(self, readouts, availability, current, presence):
        """Fuse [node, branch, hidden] readouts, leaving inactive weights exactly zero."""
        active = availability & presence.unsqueeze(-1)
        available = torch.where(active.any(dim=1))[0]
        columns = []
        for branch, scorer in enumerate(self.scorer):
            rows = torch.where(active[:, branch])[0]
            scores = current.new_full((len(current),), -torch.inf)
            if len(rows):
                logits = scorer(readouts[rows, branch]).squeeze(-1)
                scores = scores.index_copy(0, rows, logits)
            columns.append(scores)
        scores = torch.stack(columns, dim=1)
        weights = current.new_zeros(active.shape).index_copy(0, available, scores[available].softmax(dim=1))
        readouts = readouts.masked_fill(~active.unsqueeze(-1), 0)
        result = torch.where(active.any(dim=1, keepdim=True),
                             (weights.unsqueeze(-1) * readouts).sum(dim=1), current)
        return result.masked_fill(~presence.unsqueeze(-1), 0), BranchDiagnostics(active, weights)


class TemporalEncoder(nn.Module):
    """Own temporal weights only; pass the spatial encoder's input projection at use time."""

    def __init__(self, design):
        super().__init__()
        config = design["temporal"]
        self.hidden = design["hidden_dim"]
        eps = design["layer_norm_epsilon"]
        self.regular = nn.ModuleDict({
            name: GatedTemporalBranch(self.hidden, config["convolution_kernel_size"],
                                      config[name]["dilations"], design["dropout"], eps)
            for name in REGULAR_BRANCHES
        })
        self.event = EventTemporalEncoder(self.hidden, config["event"]["elapsed_unit_minutes"], eps)
        self.fusion = MaskedBranchFusion(self.hidden)

    def _branch(self, name, block, offsets, kind, projector, current, compact, skip_empty):
        availability = block.presence.any(dim=0)
        zeros = current.new_zeros(current.shape)
        if not len(offsets) or not len(current) or (skip_empty and not bool(availability.any())):
            return zeros, availability
        if compact:
            rows = torch.where(availability)[0]
            if not len(rows):
                return zeros, availability
            numeric = block.numeric.index_select(1, rows)
            categories = {key: value.index_select(1, rows) for key, value in block.categories.items()}
            presence = block.presence.index_select(1, rows)
        else:
            numeric, categories, presence = block.numeric, block.categories, block.presence
        projected = projector.project_history(kind, numeric, categories, presence, offsets)
        if name == "event":
            readout, _ = self.event(projected, presence, offsets)
        else:
            readout, _ = self.regular[name](projected, presence)
        return zeros.index_copy(0, rows, readout) if compact else readout, availability

    def forward(self, inputs: GraphInput | GraphBatch, history: PreparedHistory | tuple[PreparedHistory, ...],
                projector: InputRepresentation, *, diagnostics=False, compact=True, skip_empty=True):
        """Encode independent histories in graph row order, without reading supervision.

        For a batch, supply one prepared history per sample in Task 6 batch order.
        The default omits unavailable branches and wholly absent node sequences.
        The optional flags support reference comparisons with dropout disabled.
        """
        return self.encode_projected(inputs, history, projector, diagnostics=diagnostics,
                                     compact=compact, skip_empty=skip_empty)

    def encode_projected(self, inputs: GraphInput | GraphBatch, history: PreparedHistory | tuple[PreparedHistory, ...],
                         projector: InputRepresentation, *, current=None, diagnostics=False,
                         compact=True, skip_empty=True):
        """Reuse a current projection, with historical rows still using the same projector."""
        graph = inputs.graph
        if isinstance(inputs, GraphBatch):
            require(isinstance(history, tuple) and len(history) == len(inputs.identities),
                    "Provide one temporal history for each graph sample")
            histories = history
            identities = inputs.identities
            boundaries = {kind: graph[kind].ptr.detach().cpu().tolist() for kind in NODE_WIDTHS}
        else:
            require(isinstance(history, PreparedHistory), "Provide the current graph's temporal history")
            histories = (history,)
            identities = (inputs.identity,)
            boundaries = {kind: (0, graph[kind].num_nodes) for kind in NODE_WIDTHS}
        if current is None:
            current = projector(graph if isinstance(inputs, GraphBatch) else inputs)
        features, detail = {}, {}
        for kind in NODE_WIDTHS:
            output, info = [], []
            ids = graph[kind].global_index.detach().cpu().tolist()
            for sample, (prepared, identity) in enumerate(zip(histories, identities, strict=True)):
                start, end = boundaries[kind][sample:sample + 2]
                require(prepared.identity == identity and prepared.contract_sha256 == projector.contract_sha256
                        and prepared.global_ids[kind] == tuple(ids[start:end]), "Temporal history belongs to a different graph or node order")
                rows = current[kind][start:end]
                readouts, available = zip(*(
                    self._branch(name, prepared.branches[name][kind], prepared.offsets[name], kind, projector,
                                 rows, compact, skip_empty) for name in BRANCHES
                ), strict=True)
                fused, branches = self.fusion(torch.stack(readouts, dim=1), torch.stack(available, dim=1),
                                              rows, graph[kind].presence[start:end])
                output.append(fused)
                if diagnostics:
                    info.append(branches)
            features[kind] = torch.cat(output, dim=0)
            if diagnostics:
                detail[kind] = BranchDiagnostics(torch.cat([x.availability for x in info]),
                                                 torch.cat([x.weights for x in info]))
        return (features, detail) if diagnostics else features
