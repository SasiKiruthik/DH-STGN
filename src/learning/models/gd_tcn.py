"""Masked causal gated dilated convolutions for regular temporal grids."""

import torch
from torch import nn
from torch.nn import functional as F


class GatedTemporalLayer(nn.Module):
    def __init__(self, hidden, kernel, dilation, dropout, eps):
        super().__init__()
        self.filter = nn.Conv1d(hidden, hidden, kernel, dilation=dilation)
        self.gate = nn.Conv1d(hidden, hidden, kernel, dilation=dilation)
        self.left_padding = (kernel - 1) * dilation
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden, eps=eps)

    def forward(self, values, presence):
        """Transform [time, node, hidden], preserving every grid position."""
        values = values.masked_fill(~presence.unsqueeze(-1), 0)
        padded = F.pad(values.permute(1, 2, 0), (self.left_padding, 0))
        # Conv1d cross-correlation stores the taps from oldest to current.
        update = (self.filter(padded).tanh() * self.gate(padded).sigmoid()).permute(2, 0, 1)
        return self.norm(values + self.dropout(update)).masked_fill(~presence.unsqueeze(-1), 0)


class GatedTemporalBranch(nn.Module):
    def __init__(self, hidden, kernel, dilations, dropout, eps):
        super().__init__()
        self.layers = nn.ModuleList(GatedTemporalLayer(hidden, kernel, d, dropout, eps) for d in dilations)
        self.receptive_field = 1 + (kernel - 1) * sum(dilations)

    def sequence(self, values, presence):
        """Return masked states at each supplied grid position."""
        if not values.shape[0] or not values.shape[1]:
            return values
        for layer in self.layers:
            values = layer(values, presence)
        return values

    def forward(self, values, presence):
        """Read each node's last present position and return its availability."""
        length, nodes, hidden = values.shape
        available = presence.any(dim=0)
        if not length or not nodes:
            return values.new_zeros((nodes, hidden)), available
        values = self.sequence(values, presence)
        positions = torch.arange(length, device=values.device).unsqueeze(1)
        last = torch.where(presence, positions, -1).amax(dim=0)
        readout = values[last.clamp_min(0), torch.arange(nodes, device=values.device)]
        return readout.masked_fill(~available.unsqueeze(-1), 0), available
