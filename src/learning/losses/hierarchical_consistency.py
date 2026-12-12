"""Sparse latent train moment aggregation and station consistency."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn.functional import huber_loss

from ..data.input_validation import require
from ..models.delay_distributions import DelayMoments, HurdleLogNormal


def select_distribution(distribution, rows):
    return HurdleLogNormal(distribution.zero_logit[rows], distribution.mu[rows], distribution.sigma[rows])


def _validate_moments(moments):
    require(moments.mean.ndim == 1 and moments.mean.shape == moments.variance.shape
            and bool(torch.isfinite(moments.mean).all())
            and bool((torch.isfinite(moments.variance) & (moments.variance >= 0)).all()),
            "Hierarchy needs finite means and finite nonnegative variances")


def aggregate_moments(train: DelayMoments, group: Tensor, counts: Tensor, rho: float = .1):
    """Equal visit weights and equicorrelation without a dense covariance matrix."""
    require(math.isfinite(rho) and 0 <= rho <= 1, "Hierarchy correlation must be in [0, 1]")
    _validate_moments(train)
    require(group.dtype == counts.dtype == torch.int64 and group.shape == train.mean.shape
            and counts.ndim == 1 and bool((counts > 0).all())
            and bool(((group >= 0) & (group < len(counts))).all())
            and torch.equal(torch.bincount(group, minlength=len(counts)), counts),
            "Hierarchy aggregate requires nonempty, exactly counted groups")
    summed_means = train.mean.new_zeros(len(counts)).index_add(0, group, train.mean)
    summed_variances = train.variance.new_zeros(len(counts)).index_add(0, group, train.variance)
    positive = train.variance > 0
    # At zero use the finite backward convention of a zero square-root derivative.
    root = torch.where(positive, train.variance, 1.).sqrt().masked_fill(~positive, 0.)
    summed_roots = root.new_zeros(len(counts)).index_add(0, group, root)
    variance = ((1 - rho) * summed_variances + rho * summed_roots.square()) / counts.square()
    return DelayMoments(summed_means / counts, torch.where(counts == 1, summed_variances, variance))


@dataclass(frozen=True)
class HierarchyTerms:
    mean_loss: Tensor
    variance_loss: Tensor
    mean_difference: Tensor
    log_variance_difference: Tensor
    variance_difference: Tensor

    def combined(self, variance_coefficient=.1):
        return self.mean_loss + variance_coefficient * self.variance_loss


def consistency_terms(station: DelayMoments, aggregate: DelayMoments, *, normalize_mean=True):
    """The whole variance sum is detached only in the mean denominator."""
    _validate_moments(station)
    _validate_moments(aggregate)
    require(station.mean.shape == aggregate.mean.shape, "Hierarchy moment cohorts do not align")
    difference = station.mean - aggregate.mean
    scaled = difference / (1 + (station.variance + aggregate.variance).detach()).sqrt() if normalize_mean else difference
    log_difference = station.variance.log1p() - aggregate.variance.log1p()
    return HierarchyTerms(huber_loss(scaled, torch.zeros_like(scaled), reduction="none", delta=1.),
                          huber_loss(log_difference, torch.zeros_like(log_difference), reduction="none", delta=1.),
                          difference, log_difference, station.variance - aggregate.variance)
