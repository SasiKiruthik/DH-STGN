"""Per-row likelihoods and severe-delay objectives on aligned eligible targets."""

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from ..data.input_validation import require
from .hierarchical_consistency import select_distribution


def arrival_nll(distribution, rows, targets):
    return -select_distribution(distribution, rows).reported_log_likelihood(targets)


def station_nll(distribution, rows, targets):
    return -select_distribution(distribution, rows).station_log_likelihood(targets)


def severe_objectives(severe, rows, targets):
    require(bool(((targets == 0) | (targets == 1)).all()), "Eligible severe labels must be binary")
    logit = severe.logit[rows].double()
    bce = binary_cross_entropy_with_logits(logit, targets.double(), reduction="none")
    agreement = (logit.sigmoid() - severe.arrival_probability[rows]).square()
    return bce, agreement


def independent_departure_zero(departure):
    """An empty differentiable reduction with no departure likelihood or dwell gradient."""
    return departure.distribution.zero_logit[:0].double().sum()
