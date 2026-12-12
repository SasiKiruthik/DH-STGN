"""Zero-atom lognormal predictions and the two accepted observation laws."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ..data.input_validation import require


@dataclass(frozen=True)
class DelayMoments:
    mean: Tensor
    variance: Tensor


@dataclass(frozen=True)
class DelayInterval:
    lower: Tensor
    median: Tensor
    upper: Tensor


@dataclass(frozen=True)
class ReportedMomentBounds:
    partial_mean: Tensor
    partial_second_moment: Tensor
    mean_remainder_bound: Tensor
    second_moment_remainder_bound: Tensor


@dataclass(frozen=True)
class HurdleLogNormal:
    zero_logit: Tensor
    mu: Tensor
    sigma: Tensor

    @classmethod
    def from_raw(cls, raw: Tensor):
        """Apply the accepted bounded transforms in FP32 or greater."""
        require(raw.shape[-1:] == (3,) and raw.is_floating_point(), "Expected three floating-point delay scores")
        scores = raw if raw.dtype == torch.float64 else raw.float()
        a, b, c = scores.unbind(dim=-1)
        return cls(12 * (a / 12).tanh(), 3.5 + 5.5 * (b / 5.5).tanh(), .15 + 1.35 * c.sigmoid())

    @property
    def p(self):
        return F.logsigmoid(self.zero_logit.double()).exp()

    def latent_moments(self):
        p, positive = self.p, F.logsigmoid(-self.zero_logit.double()).exp()
        variance = self.sigma.double().square()
        plus = (self.mu.double() + variance / 2).exp()
        return DelayMoments(positive * plus, positive * plus.square() * (variance.expm1() + p))

    def _argument(self, value):
        return torch.as_tensor(value, device=self.mu.device, dtype=torch.float64)

    def latent_cdf(self, value):
        value, logit, mu, sigma = torch.broadcast_tensors(
            self._argument(value), self.zero_logit.double(), self.mu.double(), self.sigma.double(),
        )
        require(not bool(torch.isnan(value).any()), "CDF arguments cannot be NaN")
        log_p = F.logsigmoid(logit)
        result = log_p.exp().masked_fill(value < 0, 0)
        positive = value > 0
        z = (value[positive].log() - mu[positive]) / sigma[positive]
        result[positive] = -torch.expm1(F.logsigmoid(-logit[positive]) + torch.special.log_ndtr(-z))
        return result

    def latent_quantile(self, probability):
        probability, logit, mu, sigma = torch.broadcast_tensors(
            self._argument(probability), self.zero_logit.double(), self.mu.double(), self.sigma.double(),
        )
        require(bool(((probability > 0) & (probability < 1)).all()), "Quantile probabilities must lie in (0, 1)")
        p = F.logsigmoid(logit).exp()
        positive = probability > p
        result = (p + mu + sigma) * 0
        q = F.logsigmoid(-logit[positive]).exp()
        left = (probability[positive] - p[positive]) / q
        right = (1 - probability[positive]) / q
        # Invert the smaller normal tail, avoiding cancellation near one.
        tail_z = torch.special.ndtri(torch.minimum(left, right))
        z = torch.where(left <= right, tail_z, -tail_z)
        result[positive] = (mu[positive] + sigma[positive] * z).exp()
        return result

    def reported_quantile(self, probability):
        """Smallest reported minute whose upper-bin CDF covers the probability."""
        u = self._argument(probability)
        k = (self.latent_quantile(u) - .5).ceil().clamp_min(0)
        previous_covers = (k > 0) & (self.latent_cdf(k - .5) >= u)
        k = torch.where(previous_covers, k - 1, k)
        return torch.where(self.latent_cdf(k + .5) < u, k + 1, k).to(torch.int64)

    def reported_cdf(self, value):
        return self.latent_cdf(self._argument(value).floor() + .5)

    def reported_moment_bounds(self, last_minute: int, *, block_size: int = 128):
        """Offline bounded tail summation with residual bounds from truncated X moments."""
        require(last_minute >= 1 and block_size >= 1, "Reported moment summation needs positive bounds")
        first = self.mu.double() * 0
        second = torch.zeros_like(first)
        for start in range(1, last_minute + 1, block_size):
            minute = torch.arange(start, min(start + block_size, last_minute + 1),
                                  device=self.mu.device, dtype=torch.float64)
            minute = minute.reshape((len(minute),) + (1,) * self.mu.ndim)
            mass = self.survival_above_positive(minute - .5)
            first = first + mass.sum(dim=0)
            second = second + ((2 * minute - 1) * mass).sum(dim=0)
        mu, scale = self.mu.double(), self.sigma.double()
        variance = scale.square()
        log_tail = math.log(last_minute + .5)
        log_positive = F.logsigmoid(-self.zero_logit.double())
        t0, t1, t2 = (
            (log_positive + order * mu + .5 * order**2 * variance
             + torch.special.log_ndtr((mu + order * variance - log_tail) / scale)).exp()
            for order in (0, 1, 2)
        )
        # On Y > last_minute, X >= last_minute + .5 and Y <= X + .5.
        return ReportedMomentBounds(first, second, t1 + .5 * t0, t2 + t1 + .25 * t0)

    def interval(self, lower=.05, upper=.95, *, reported=False):
        quantile = self.reported_quantile if reported else self.latent_quantile
        return DelayInterval(quantile(lower), quantile(.5), quantile(upper))

    def survival_above_positive(self, threshold):
        threshold = self._argument(threshold)
        require(bool((threshold > 0).all()), "A positive threshold is required")
        z = (threshold.log() - self.mu.double()) / self.sigma.double()
        return (F.logsigmoid(-self.zero_logit.double()) + torch.special.log_ndtr(-z)).exp()

    def _observed(self, targets, mask):
        require(targets.shape == self.mu.shape and targets.device == self.mu.device,
                "Targets must align one-to-one with forecast rows")
        if mask is None:
            mask = torch.ones_like(targets, dtype=torch.bool)
        require(mask.dtype == torch.bool and mask.shape == targets.shape and mask.device == targets.device,
                "Observation mask must be boolean and aligned with forecasts")
        y = targets[mask].double()
        require(bool((torch.isfinite(y) & (y >= 0)).all()), "Available delays must be finite and nonnegative")
        logit = self.zero_logit[mask].double()
        return y, F.logsigmoid(logit), F.logsigmoid(-logit), self.mu[mask].double(), self.sigma[mask].double()

    def reported_log_likelihood(self, targets, mask=None):
        """Log mass for valid integer-minute observations, in original selected order."""
        y, log_p, log_positive, mu, sigma = self._observed(targets, mask)
        require(bool((y == y.floor()).all()), "Reported train delays must be integer minutes")
        zero = y == 0
        result = (log_p + mu + sigma) * 0
        result[zero] = torch.logaddexp(log_p[zero], log_positive[zero] + torch.special.log_ndtr(
            (math.log(.5) - mu[zero]) / sigma[zero],
        ))
        positive = ~zero
        if bool(positive.any()):
            yp, mup, sp = y[positive], mu[positive], sigma[positive]
            left = ((yp - .5).log() - mup) / sp
            width = torch.log1p((yp - .5).reciprocal()) / sp
            result[positive] = log_positive[positive] + normal_interval_log_mass(left, width)
        return result

    def station_log_likelihood(self, targets, mask=None):
        """Log atom or fractional positive density for valid station delays."""
        y, log_p, log_positive, mu, sigma = self._observed(targets, mask)
        result = log_p + (mu + sigma) * 0
        positive = y > 0
        log_y = y[positive].log()
        z = (log_y - mu[positive]) / sigma[positive]
        result[positive] = log_positive[positive] - log_y - sigma[positive].log() - .5 * (
            math.log(2 * math.pi) + z.square()
        )
        return result


def normal_interval_log_mass(left, width):
    """Stable normal bin mass in FP64 using CDF or survival on the appropriate side."""
    lo, step = left.double(), width.double()
    hi = lo + step
    right_tail = lo >= 0
    a, b = torch.empty_like(lo), torch.empty_like(lo)
    a[right_tail], b[right_tail] = torch.special.log_ndtr(-lo[right_tail]), torch.special.log_ndtr(-hi[right_tail])
    a[~right_tail], b[~right_tail] = torch.special.log_ndtr(hi[~right_tail]), torch.special.log_ndtr(lo[~right_tail])
    result = torch.empty_like(a)
    separable = a > b
    result[separable] = a[separable] + torch.log(-torch.expm1(b[separable] - a[separable]))
    # For bins narrower than the floating-point separation of the log-CDFs,
    # the normal density is constant on the bin to machine precision.
    midpoint = lo[~separable] + .5 * step[~separable]
    result[~separable] = step[~separable].log() - .5 * (math.log(2 * math.pi) + midpoint.square())
    return result
