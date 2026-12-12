"""Gated recurrence on strictly earlier irregular event positions."""

import torch
from torch import nn
from torch.nn import functional as F

from ..data.input_validation import require


class EventTemporalEncoder(nn.Module):
    def __init__(self, hidden, elapsed_unit, eps):
        super().__init__()
        self.candidate = nn.Linear(2 * hidden + 1, hidden)
        self.gate = nn.Linear(2 * hidden + 1, hidden)
        self.norm = nn.LayerNorm(hidden, eps=eps)
        self.theta = nn.Parameter(torch.zeros(hidden))
        self.elapsed_unit = elapsed_unit

    def forward(self, values, presence, offsets, *, return_sequence=False):
        """Read out at the issue time; optionally return states emitted at event times."""
        require(offsets.dtype == torch.int64 and offsets.shape == values.shape[:1]
                and bool((offsets < 0).all()) and bool((offsets[1:] > offsets[:-1]).all()),
                "Event offsets must be increasing, strictly earlier int64 minutes")
        _, nodes, hidden = values.shape
        state = values.new_zeros((nodes, hidden))
        seen = presence.new_zeros(nodes)
        last = offsets.new_zeros(nodes)
        rate = F.softplus(self.theta)
        emitted = []
        for step, offset in enumerate(offsets):
            rows = torch.where(presence[step])[0]
            gap = torch.where(seen[rows], offset - last[rows], 0).to(values.dtype) / self.elapsed_unit
            decayed = state[rows] * torch.exp(-gap.unsqueeze(-1) * rate)
            affine = torch.cat((values[step, rows], decayed, gap.log1p().unsqueeze(-1)), dim=-1)
            candidate = self.candidate(affine).tanh()
            gate = self.gate(affine).sigmoid()
            update = self.norm(gate * candidate + (1 - gate) * decayed)
            state = state.index_copy(0, rows, update)
            last[rows] = offset
            seen[rows] = True
            if return_sequence:
                emitted.append(values.new_zeros((nodes, hidden)).index_copy(0, rows, update))
        age = -last.to(values.dtype) / self.elapsed_unit
        readout = state * torch.exp(-age.unsqueeze(-1) * rate)
        if return_sequence:
            return readout, seen, torch.stack(emitted) if emitted else values.new_zeros(values.shape)
        return readout, seen
