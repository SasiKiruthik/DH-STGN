"""Independent likelihood and summary checks on the accepted reported and latent scales."""

from itertools import product
import math

import numpy as np
import pytest
from scipy import integrate, special
import torch

from src.learning.models.delay_distributions import HurdleLogNormal


@pytest.fixture(scope="module", autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("mu,scale,zero_logit", tuple(product((-2., 9.), (.15, 1.5), (-12., 12.))))
def test_extreme_likelihood_against_independent_scaled_quadrature(mu, scale, zero_logit):
    train = torch.tensor([0, 1, 59, 60, 4336, 1e16], dtype=torch.float64)
    station = torch.tensor([0, 1e-30, .125, 18.125, 4336, 1e20], dtype=torch.float64)
    leaves = [torch.full_like(train, x, requires_grad=True) for x in (zero_logit, mu, scale)]
    distribution = HurdleLogNormal(*leaves)
    likelihood = distribution.reported_log_likelihood(train)
    fractions = distribution.station_log_likelihood(station)
    log_p = float(special.log_expit(zero_logit))
    log_positive = float(special.log_expit(-zero_logit))
    expected = [np.logaddexp(log_p, log_positive + special.log_ndtr((math.log(.5) - mu) / scale))]
    for y in train.tolist()[1:]:
        left = (math.log(y - .5) - mu) / scale
        width = math.log1p(1 / (y - .5)) / scale
        mid = left + width / 2
        # Integrate the density divided by its midpoint value, even in extreme tails.
        scaled = integrate.quad(lambda t: math.exp(-.5 * width * (t - .5) * (2 * left + width * (t + .5))),
                                0, 1, epsabs=1e-11)[0]
        expected.append(log_positive + math.log(width * scaled) - .5 * (math.log(2 * math.pi) + mid * mid))
    observed = [log_p]
    for y in station.tolist()[1:]:
        z = (math.log(y) - mu) / scale
        observed.append(log_positive - math.log(y * scale) - .5 * (math.log(2 * math.pi) + z * z))
    torch.testing.assert_close(likelihood, torch.tensor(expected), atol=3e-7, rtol=1e-9)
    torch.testing.assert_close(fractions, torch.tensor(observed, dtype=torch.float64), atol=3e-7, rtol=1e-9)
    (-likelihood.sum() - fractions.sum()).backward()
    assert all(torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0 for x in leaves)


def test_bounded_head_transforms_fp32_extremes_and_finite_gradients():
    raw = torch.tensor([[-1e4, -1e4, -1e4], [0, 0, 0], [1e4, 1e4, 1e4]], requires_grad=True)
    distribution = HurdleLogNormal.from_raw(raw)
    torch.testing.assert_close(distribution.mu, torch.tensor([-2., 3.5, 9.]))
    torch.testing.assert_close(distribution.sigma, torch.tensor([.15, .825, 1.5]))
    torch.testing.assert_close(distribution.p, torch.tensor(special.expit(np.array([-12., 0., 12.]))))
    values = distribution.reported_log_likelihood(torch.tensor([4336., 0., 1.]))
    values.sum().backward()
    assert torch.isfinite(values).all() and torch.isfinite(raw.grad).all()


def test_latent_moments_quantile_atom_and_reported_integer_boundaries():
    d = HurdleLogNormal(torch.full((4,), -.9), torch.full((4,), 2.), torch.full((4,), .53))
    p = float(special.expit(-.9))
    plus = math.exp(2 + .53 ** 2 / 2)
    mean = (1 - p) * plus
    var = (1 - p) * math.exp(4 + 2 * .53 ** 2) - mean**2
    moments = d.latent_moments()
    torch.testing.assert_close(moments.mean, torch.full((4,), mean, dtype=torch.float64), rtol=1e-6, atol=1e-9)
    torch.testing.assert_close(moments.variance, torch.full((4,), var, dtype=torch.float64), rtol=1e-6, atol=1e-9)
    torch.testing.assert_close(d.latent_cdf(0), d.p)
    assert not d.latent_quantile(d.p).any()
    probability = torch.tensor([.05, .5, .9, .95], dtype=torch.float64)
    expected = np.array([0 if u <= p else math.exp(2 + .53 * special.ndtri((u - p) / (1-p)))
                         for u in probability.tolist()])
    torch.testing.assert_close(d.latent_quantile(probability), torch.as_tensor(expected), rtol=2e-6, atol=1e-8)
    bins = torch.tensor([0, 1, 15, 45])
    cdf = d.latent_cdf(bins + .5)
    assert torch.equal(d.reported_quantile(cdf), bins)
    assert torch.equal(d.reported_quantile(torch.nextafter(cdf, torch.ones_like(cdf))), bins + 1)
    values = d.latent_cdf(torch.tensor([-2., 0., 1., 60.]))
    assert values[0] == 0 and bool((values.diff() >= 0).all())
    for reported in (False, True):
        interval = d.interval(reported=reported)
        assert ((interval.lower <= interval.median) & (interval.median <= interval.upper)).all()
    with pytest.raises(ValueError, match="Quantile probabilities"):
        d.latent_quantile(1.)


def test_mask_before_logs_empty_valid_rows_and_explicit_label_errors():
    raw = torch.zeros(3, 3, requires_grad=True)
    d = HurdleLogNormal.from_raw(raw)
    y = torch.tensor([float("nan"), -4., 1.])
    one = torch.tensor([False, False, True])
    empty = torch.zeros(3, dtype=torch.bool)
    assert torch.isfinite(d.station_log_likelihood(y, one)).all()
    assert torch.isfinite(d.reported_log_likelihood(y, one)).all()
    result = d.station_log_likelihood(y, empty).sum() + d.reported_log_likelihood(y, empty).sum()
    result.backward()
    assert not raw.grad.any()
    with pytest.raises(ValueError, match="nonnegative"):
        d.station_log_likelihood(y)
    with pytest.raises(ValueError, match="integer"):
        d.reported_log_likelihood(torch.tensor([0., 1.5, 10.]))


def test_offline_reported_moments_and_residual_bounds():
    d = HurdleLogNormal(torch.tensor([-.9, .8]), torch.tensor([1.5, 3.]), torch.tensor([.6, 1.]))
    low = d.reported_moment_bounds(9, block_size=2)
    high = d.reported_moment_bounds(1500)
    for suffix in ("mean", "second_moment"):
        partial = getattr(low, f"partial_{suffix}")
        more = getattr(high, f"partial_{suffix}")
        assert bool(((more >= partial) & (more <= partial + getattr(low, f"{suffix}_remainder_bound"))).all())
    bins = torch.arange(10)[:, None].expand(-1, 2)
    pmf = d.reported_cdf(bins) - d.reported_cdf(bins - 1)
    length = bins[-1].double()
    torch.testing.assert_close(low.partial_mean, (pmf * bins).sum(dim=0) + length * (1 - d.reported_cdf(bins[-1])))
