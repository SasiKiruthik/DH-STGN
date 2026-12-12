"""Independent numerical, lineage and gradient references for Task 13."""

from dataclasses import replace
from datetime import timedelta
import math

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from scripts.validate_learning_environment import ROOT
from src.learning.data.batching import GraphSample, batch_samples
from src.learning.data.forecast_inputs import batch_issued_forecasts
from src.learning.data.input_validation import FrozenContract
from src.learning.data.supervision_adapter import Supervision, TensorRows
from src.learning.losses.hierarchical_consistency import aggregate_moments, consistency_terms
from src.learning.losses.multitask_loss import (
    HIERARCHY_WARMUP, TASK_WEIGHTS, MultitaskLoss, ObjectiveSettings, normalize_objectives,
)
from src.learning.losses.normalization import SampledCutoffs, update_scale
from src.learning.losses.task_objectives import arrival_nll, independent_departure_zero, severe_objectives, station_nll
from src.learning.losses.training_weights import FAMILIES, Multiplicities, TrainingWeights
from src.learning.models.delay_distributions import DelayMoments, HurdleLogNormal
from src.learning.models.dhstgn import DHSTGN, ForecastPredictions
from src.learning.models.prediction_heads import PredictionHeads, SevereDelay
from test_prediction_heads import fixture


def fp(values, *, grad=False):
    return torch.tensor(values, dtype=torch.float64, requires_grad=grad)


def integer(values):
    return torch.tensor(values, dtype=torch.int64)


def boolean(values):
    return torch.tensor(values, dtype=torch.bool)


@pytest.fixture(scope="module")
def contract():
    return FrozenContract.read(ROOT)


@pytest.fixture(scope="module")
def design():
    return yaml.safe_load((ROOT / "configs/model_design.yaml").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def deterministic_execution():
    before = torch.get_num_threads()
    torch.set_num_threads(4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        yield
    torch.set_num_threads(before)


def _with_metadata(issued, rows):
    identity, = issued.identities
    return replace(rows, metadata=rows.metadata | {name: (getattr(identity, attribute),) * len(rows) for name, attribute in
                   (("split", "split"), ("family", "family"), ("prediction_cutoff", "cutoff"))})


def case(contract, minute, *, event=False, empty=False, eligible=2):
    graph, issued = fixture(contract, minute=minute, event=event, empty=empty)
    graph = replace(graph, identity=replace(graph.identity, split="context" if empty else "train"))
    issued = replace(issued, identities=(graph.identity,))
    issued = replace(issued, train=_with_metadata(issued, issued.train), station=_with_metadata(issued, issued.station))
    n = len(issued.train)
    hour = minute // 60
    mask = boolean([i < eligible for i in range(n)])
    train = TensorRows({"sample_id": issued.train["sample_id"], "arrival_delay_minutes": fp([0, 73][:n]),
                        "severe_delay": fp([0, 1][:n]), "arrival_mask": mask, "severe_mask": mask,
                        "independent_departure_provenance": torch.zeros_like(mask)},
                       {"source_row_number": (100, 101)[:n], "source_row_id": ("a", "b")[:n],
                        "candidate_actual_hour": (hour,) * n, "candidate_scheduled_hour": (hour,) * n})
    if event or empty:
        return graph, issued, Supervision(train)
    station = issued.station
    station = TensorRows({name: station[name].repeat(2) for name in
                         ("station_index", "station_local_index", "horizon_hours", "target_hour")} |
                         {"target_available": boolean([True, False, False, True, False, False]),
                          "eligible_observation_count": integer([2, 0, 0, 2, 0, 0]),
                          "target_mean_minutes": fp([2.75, float("nan"), -1, 3.25, -1, float("inf")])},
                         {name: values * 2 for name, values in station.metadata.items()} |
                         {"view": ("actual",) * 3 + ("scheduled",) * 3})
    groups = TensorRows({"station_target_index": integer([0, 3]), "full_station_target_member_count": integer([2, 2]),
                         "matched_query_count": integer([2, 2]), "matched_unique_visit_count": integer([2, 2]),
                         "full_cohort_alignment": boolean([True, True]), "partial_cohort_alignment": boolean([False, False])},
                        {"key": tuple((view, "train", hour, 1, hour, "ST1") for view in ("actual", "scheduled"))})
    members = TensorRows({"sample_id": train["sample_id"].repeat(2), "source_row_number": integer([100, 101] * 2),
                          "group_index": integer([0, 0, 1, 1]), "train_target_index": integer([0, 1, 0, 1])}, {})
    return graph, issued, Supervision(train, station, groups, members)


def multiplicity(keys, held_out=()):
    names = ("visit",) if isinstance(next(iter(keys or held_out)), int) else ("station", "hour")
    rows = [(key,) if isinstance(key, int) else key for key in (*keys, *held_out)]
    frame = pl.DataFrame([(*key, split) for key, split in
                         zip(rows, ["train"] * len(keys) + ["validation" if i % 2 == 0 else "test"
                                                          for i in range(len(held_out))], strict=True)],
                        schema=[*names, "split"], orient="row")
    return Multiplicities.from_training_rows(frame.lazy(), names)


def inventory():
    arrival = {FAMILIES[0]: multiplicity([100, 100, 101]), FAMILIES[1]: multiplicity([100, 101, 101, 101])}
    station = multiplicity([(1, 2), (1, 2), (1, 3), (1, 3)])
    hierarchy = multiplicity([(1, 2), (1, 3), (1, 3)])
    return TrainingWeights({(task, family): entry for family, entry in arrival.items() for task in ("arrival", "severe")} |
                           {("station", "actual"): station, ("station", "scheduled"): hierarchy,
                            ("hierarchy", "actual"): hierarchy, ("hierarchy", "scheduled"): station},
                           {FAMILIES[0]: {120, 180}, FAMILIES[1]: {121, 122, 181}})


def predict(heads, issued, train=None, station=None):
    width = heads.arrival.in_features
    if train is None:
        train = torch.linspace(-.5, .6, len(issued.train) * width).reshape(-1, width)
    if station is None:
        station = torch.linspace(-1., .8, len(issued.station) * width).reshape(-1, width)
    return ForecastPredictions(issued, heads(train, station, issued.timing))


def test_likelihoods_and_severe_against_scalar_references():
    z, mu, sigma = fp([-.4, .2, 1.3], grad=True), fp([2, 1.6, 4], grad=True), fp([.8, .6, 1], grad=True)
    distribution = HurdleLogNormal(z, mu, sigma)
    points = (0., 8., 64.)
    severe_logits = fp([-2., .1, 1.], grad=True)
    p = lambda value: 1 / (1 + math.exp(-value))
    phi = lambda value: (1 + math.erf(value / math.sqrt(2))) / 2
    mixture = [(p(a), b, c) for a, b, c in zip(z.tolist(), mu.tolist(), sigma.tolist(), strict=True)]
    rounded = []
    for point, (a, b, c) in zip(points, mixture, strict=True):
        top = phi((math.log(point + .5) - b) / c)
        mass = a + (1 - a) * top if point == 0 else (1 - a) * (top - phi((math.log(point - .5) - b) / c))
        rounded.append(-math.log(mass))
    arrival = arrival_nll(distribution, integer([0, 1, 2]), fp(points))
    assert arrival.tolist() == pytest.approx(rounded)
    target = 5.125
    a, b, c = mixture[1]
    density = (1 - a) * math.exp(-.5 * ((math.log(target) - b) / c) ** 2) / (target * c * math.sqrt(2 * math.pi))
    station = station_nll(distribution, integer([1, 0]), fp([target, 0]))
    assert station.tolist() == pytest.approx([-math.log(density), -math.log(mixture[0][0])])
    severe = SevereDelay(severe_logits, distribution.survival_above_positive(59.5))
    bce, agreement = severe_objectives(severe, integer([2, 0]), fp([1, 0]))
    assert bce.tolist() == pytest.approx([math.log1p(math.exp(-1)), math.log1p(math.exp(-2))])
    expected = [(p(severe_logits[i].item()) - (1 - a) * phi((b - math.log(59.5)) / c)) ** 2
                for i in (2, 0) for a, b, c in (mixture[i],)]
    assert agreement.tolist() == pytest.approx(expected)
    assert all(g.abs().sum() > 0 for g in torch.autograd.grad(agreement.sum(), (severe_logits, z, mu, sigma)))


def test_extreme_observations_and_empty_gradients():
    raw = fp([[a, b, c] for a in (-200, 200) for b in (-200, 200) for c in (-200, 200)], grad=True)
    dist = HurdleLogNormal.from_raw(raw)
    rows = torch.arange(len(raw))
    loss = arrival_nll(dist, rows, fp([4336] * len(raw))).sum() + station_nll(dist, rows, fp([1e-30] * len(raw))).sum()
    assert torch.isfinite(loss) and torch.isfinite(torch.autograd.grad(loss, raw)[0]).all()
    dist = HurdleLogNormal.from_raw(raw)
    severe = SevereDelay(raw[:, 0], dist.survival_above_positive(59.5))
    empty = (arrival_nll(dist, rows[:0], fp([])).sum() + station_nll(dist, rows[:0], fp([])).sum()
             + sum(value.sum() for value in severe_objectives(severe, rows[:0], fp([]))))
    assert empty == 0 and not torch.autograd.grad(empty, raw)[0].count_nonzero()
    with pytest.raises(ValueError, match="finite"):
        arrival_nll(dist, rows[:1], fp([float("nan")]))
    with pytest.raises(ValueError, match="integer"):
        arrival_nll(dist, rows[:1], fp([1.25]))
    with pytest.raises(ValueError, match="binary"):
        severe_objectives(severe, rows[:1], fp([float("nan")]))


@pytest.mark.parametrize("rho", [0., .1, 1.])
def test_sparse_aggregation_matches_dense_covariance_and_is_permutation_invariant(rho):
    means = fp([1, 8, 3, 3, 1], grad=True)
    variance = fp([0, 4, 100, 100, 1], grad=True)
    group, counts = integer([1, 0, 1, 1, 2]), integer([1, 3, 1])
    prediction = aggregate_moments(DelayMoments(means, variance), group, counts, rho)
    for i, count in enumerate(counts.tolist()):
        v = variance.detach().numpy()[group == i]
        d = np.diag(np.sqrt(v))
        covariance = d @ ((1 - rho) * np.eye(count) + rho * np.ones((count, count))) @ d
        assert np.linalg.eigvalsh(covariance).min() >= -1e-12
        assert prediction.mean[i] == means[group == i].mean()
        assert prediction.variance[i].item() == pytest.approx(covariance.mean())
    assert torch.equal(prediction.variance[[0, 2]], variance[[1, 4]])
    reverse = aggregate_moments(DelayMoments(means.flip(0), variance.flip(0)), group.flip(0), counts, rho)
    torch.testing.assert_close(prediction.variance, reverse.variance)
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(prediction.variance.sum(), (variance,)))


@pytest.mark.parametrize("rho", [-.01, 1.01, math.inf, math.nan])
def test_invalid_rho(rho):
    with pytest.raises(ValueError, match="correlation"):
        aggregate_moments(DelayMoments(fp([1]), fp([0])), integer([0]), integer([1]), rho)


def test_mean_stop_gradient_variance_routing_huber_and_epsilon():
    tm, tv, sm, sv = (fp(values, grad=True) for values in ([1, 4, 5], [0, 3, 2], [1, 7, 5.5], [0, 5, 1]))
    group = aggregate_moments(DelayMoments(tm, tv), integer([0, 1, 2]), integer([1, 1, 1]))
    output = consistency_terms(DelayMoments(sm, sv), group)
    assert output.mean_loss.tolist() == pytest.approx([0, .5, .03125])
    expected = [.5 * (math.log(6) - math.log(4)) ** 2, .5 * (math.log(2) - math.log(3)) ** 2]
    assert output.variance_loss.tolist() == pytest.approx([0, *expected])
    gradients = torch.autograd.grad(output.mean_loss.sum(), (tm, sm, tv, sv), allow_unused=True)
    assert gradients[0][1] == -gradients[1][1] and gradients[0][1] != 0 and gradients[2:] == (None, None)
    for gradient in torch.autograd.grad(output.variance_loss.sum(), (tv, sv)):
        assert torch.isfinite(gradient).all() and gradient[0] == 0 and gradient[1] != 0
    extreme_moments = (fp([2e5], grad=True), fp([1e10], grad=True), fp([.001], grad=True), fp([0], grad=True))
    extreme = consistency_terms(DelayMoments(*extreme_moments[:2]), DelayMoments(*extreme_moments[2:]))
    assert torch.isfinite(extreme.combined()).all()
    assert all(torch.isfinite(gradient).all() for gradient in torch.autograd.grad(extreme.combined().sum(), extreme_moments))


def test_training_population_isolation_strata_and_empty_denominators():
    first = multiplicity([100, 100, 101], (100, 999))
    other = multiplicity([101, 100, 100], (888, 101))
    np.testing.assert_equal(first.keys, other.keys)
    np.testing.assert_equal(first.counts, other.counts)
    assert first.lookup(np.array([[100], [100], [101]]), device="cpu").tolist() == [.5, .5, 1.]
    assert first.denominator == 2 and first.issue_count == 3
    no_train = multiplicity([], (100, 999))
    assert no_train.denominator == no_train.issue_count == 0
    assert update_scale(386, 1, 0) == update_scale(386, 0, 500) == 0
    full = inventory()
    assert full.fingerprint == inventory().fingerprint
    assert full.strata["arrival", FAMILIES[1]].counts.tolist() == [1, 3]
    assert full.strata["station", "actual"].counts.tolist() == [2, 2]
    assert full.strata["hierarchy", "actual"].counts.tolist() == [1, 2]
    assert full.strata["hierarchy", "scheduled"].counts.tolist() == [2, 2]


def test_full_population_exact_visit_macro_objective():
    weights = inventory()
    hourly = fp([1., 7., 4.])
    event = fp([3., 5., 8., 2.])
    strata = {("arrival", FAMILIES[0]): (hourly * fp([.5, .5, 1.])).sum(),
              ("arrival", FAMILIES[1]): (event * fp([1., 1 / 3, 1 / 3, 1 / 3])).sum()}
    result = normalize_objectives(strata, {}, weights, SampledCutoffs(2, 3), ObjectiveSettings(), 8, fp(0))
    reference = .5 * (((1 + 7) / 2 + 4) / 2 + (3 + (5 + 8 + 2) / 3) / 2)
    assert result.total.item() == pytest.approx(reference)


@pytest.mark.parametrize("wrong", ["sample", "visit", "duplicate", "cutoff", "split", "interval", "group", "station"])
def test_structural_corruption_fails(contract, design, wrong):
    _, issued, labels = case(contract, 120)
    train, groups, members, station = labels.train, labels.groups, labels.members, labels.station
    change = lambda rows, name, values: replace(rows, tensors=rows.tensors | {name: integer(values)})
    if wrong == "sample":
        members = change(members, "sample_id", [0, 1201, 1202, 1201])
    elif wrong == "visit":
        members = change(members, "source_row_number", [999, 101, 100, 101])
    elif wrong == "duplicate":
        members = change(members, "source_row_number", [100, 100, 100, 101])
    elif wrong in ("cutoff", "split"):
        key = list(groups.metadata["key"][0])
        key[2 if wrong == "cutoff" else 1] = 97 if wrong == "cutoff" else "test"
        groups = replace(groups, metadata={"key": (tuple(key), groups.metadata["key"][1])})
    elif wrong == "interval":
        train = replace(train, metadata=train.metadata | {"candidate_actual_hour": (3, 2)})
    elif wrong == "group":
        members = change(members, "group_index", [9, 0, 1, 1])
    else:
        station = change(station, "station_local_index", [9, 0, 0, 0, 0, 0])
    objective = MultitaskLoss(inventory(), ObjectiveSettings())
    with pytest.raises(ValueError):
        objective(predict(PredictionHeads(design), issued), Supervision(train, station, groups, members),
                  epoch=8, sampled=SampledCutoffs(1, 0))


def test_masks_partial_availability_and_order(contract, design):
    _, issued, labels = case(contract, 120, eligible=1)
    heads = PredictionHeads(design)
    prediction = predict(heads, issued)
    loss = MultitaskLoss(inventory(), ObjectiveSettings())
    sampled = SampledCutoffs(1, 0)
    corrupted = replace(labels.train, tensors=labels.train.tensors |
                        {"arrival_delay_minutes": fp([0, float("nan")]), "severe_delay": fp([0, 19])})
    result = loss(prediction, replace(labels, train=corrupted), epoch=8, sampled=sampled)
    assert result.valid_counts["arrival", FAMILIES[0]] == 1 and result.valid_counts["hierarchy", "actual"] == 0
    assert torch.isfinite(result.total)
    _, _, labels = case(contract, 120)
    groups = replace(labels.groups, tensors=labels.groups.tensors |
                     {"full_station_target_member_count": integer([3, 2]),
                      "full_cohort_alignment": boolean([False, True]), "partial_cohort_alignment": boolean([True, False])})
    station = replace(labels.station, tensors=labels.station.tensors |
                      {"eligible_observation_count": integer([3, 0, 0, 2, 0, 0])})
    partial = loss(prediction, replace(labels, groups=groups, station=station), epoch=8, sampled=sampled)
    scheduled = MultitaskLoss(inventory(), ObjectiveSettings(station_view="scheduled"))
    assert partial.valid_counts["hierarchy", "actual"] == 0
    assert scheduled(prediction, replace(labels, groups=groups, station=station), epoch=8,
                     sampled=sampled).valid_counts["hierarchy", "scheduled"] == 1
    reversed_order = replace(labels.train, tensors=labels.train.tensors | {"query_index": integer([1, 0])})
    with pytest.raises(ValueError, match="issued query identity"):
        loss(prediction, replace(labels, train=reversed_order), epoch=8, sampled=sampled)
    flipped = TensorRows({key: values.flip(0) for key, values in reversed_order.tensors.items()
                          if key != "query_index"} | {"query_index": integer([1, 0])},
                         {key: values[::-1] for key, values in labels.train.metadata.items()})
    aligned = loss.align(prediction, replace(labels, train=flipped), sampled)
    assert aligned.arrival.prediction_rows.tolist() == [0, 1]
    assert aligned.arrival.targets.tolist() == [0, 73]


def test_warmup_and_total_coefficients(contract, design):
    training = yaml.safe_load((ROOT / "configs/training_initial.yaml").read_text(encoding="utf-8"))
    settings = ObjectiveSettings.from_config(design, training)
    assert [settings.coefficients(epoch)["hierarchy"] for epoch in range(1, 10)] == [*HIERARCHY_WARMUP.values(), .1]
    assert settings.coefficients(8) == TASK_WEIGHTS
    with pytest.raises(ValueError, match="one-based"):
        settings.coefficients(0)
    _, issued, labels = case(contract, 120)
    preds = predict(PredictionHeads(design), issued)
    loss = MultitaskLoss(inventory(), settings)
    sampled = SampledCutoffs(1, 0)
    result = loss(preds, labels, epoch=6, sampled=sampled)
    reference = (result.normalized["arrival"] + result.normalized["station"] + .5 * result.normalized["severe_classification"]
                 + .06 * result.normalized["hierarchy"] + .05 * result.normalized["severe_probability_consistency"])
    torch.testing.assert_close(result.total, reference)
    assert result.normalized["independent_departure"] == 0
    assert not torch.autograd.grad(independent_departure_zero(preds.heads.departure),
                                   preds.heads.arrival.zero_logit, retain_graph=True)[0].count_nonzero()
    warm = loss(preds, labels, epoch=3, sampled=sampled)
    assert warm.normalized["hierarchy"] > 0 and warm.weighted["hierarchy"] == 0
    assert not torch.autograd.grad(warm.weighted["hierarchy"], preds.heads.station.mu)[0].count_nonzero()
    assert replace(settings, hierarchy_mode="off").coefficients(8)["hierarchy"] == 0
    assert replace(settings, hierarchy_mode="mean_only").variance_coefficient == 0
    assert replace(settings, severe_agreement=False).coefficients(8)["severe_probability_consistency"] == 0


def test_gradient_accumulation_independent_batch_and_normalization(contract, design):
    samples = (case(contract, 120), case(contract, 121, event=True, eligible=1), case(contract, 122, event=True, eligible=0))
    heads = PredictionHeads(design).eval()
    loss = MultitaskLoss(inventory(), ObjectiveSettings())
    sampled = SampledCutoffs(1, 2)
    individual = []
    for _, issued, labels in samples:
        output = loss(predict(heads, issued), labels, epoch=8, sampled=sampled)
        output.total.backward()
        individual.append(output.total.detach())
        del output
    accumulated = [p.grad.detach().clone() for p in heads.parameters()]
    heads.zero_grad(set_to_none=True)
    batch = batch_samples([GraphSample(graph, issued.train_queries, labels) for graph, issued, labels in samples])
    combined = batch_issued_forecasts(batch, tuple(issued for _, issued, _ in samples))
    # Concatenate identical deterministic features so independent graph sizes do not affect initialization.
    train = torch.cat([torch.linspace(-.5, .6, len(issued.train) * 128).reshape(-1, 128) for _, issued, _ in samples])
    station = torch.cat([torch.linspace(-1., .8, len(issued.station) * 128).reshape(-1, 128) for _, issued, _ in samples])
    preds = predict(heads, combined, train, station)
    batched = loss(preds, batch.supervision, epoch=8, sampled=sampled)
    torch.testing.assert_close(batched.total, sum(individual), atol=1e-6, rtol=1e-6)
    batched.total.backward()
    for p, expected in zip(heads.parameters(), accumulated, strict=True):
        torch.testing.assert_close(p.grad, expected, atol=2e-5, rtol=2e-6)
    assert batched.valid_counts["arrival", FAMILIES[1]] == 1
    key = "arrival", FAMILIES[0]
    event_key = "arrival", FAMILIES[1]
    ref = .5 * (2 / (1 * 2) * batched.numerators[key] + 3 / (2 * 2) * batched.numerators[event_key])
    torch.testing.assert_close(batched.normalized["arrival"], ref)
    local = .5 * (batched.numerators[key] / 1.5 + batched.numerators[event_key] / 2)
    assert not torch.isclose(local, ref)
    full = loss(preds, batch.supervision, epoch=8, sampled=SampledCutoffs(2, 3))
    torch.testing.assert_close(full.normalized["arrival"], .25 * (full.numerators[key] + full.numerators[event_key]))
    wrong = batch.supervision.members
    wrong = replace(wrong, tensors=wrong.tensors | {"sample_index": torch.ones_like(wrong["sample_index"])})
    with pytest.raises(ValueError, match="cross-snapshot"):
        loss(preds, replace(batch.supervision, members=wrong), epoch=8, sampled=sampled)
    with pytest.raises(ValueError, match="sampled cutoff count"):
        loss(preds, batch.supervision, epoch=8, sampled=SampledCutoffs(1, 1))


def test_context_zero_and_parameter_inventory(contract, design):
    _, issued, labels = case(contract, 0, empty=True)
    model = DHSTGN(contract, design)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 2171943
    assert not tuple(model.heads.departure.parameters())
    objective = MultitaskLoss(inventory(), ObjectiveSettings())
    result = objective(predict(model.heads, issued), labels, epoch=8, sampled=SampledCutoffs(0, 0))
    assert result.total == 0
    result.total.backward()
    assert all(p.grad is not None and not p.grad.count_nonzero() for p in model.heads.parameters())


def test_combined_loss_and_gradients_match_independent_closed_form(contract, design):
    _, issued, labels = case(contract, 120)
    module = PredictionHeads(design)
    pred = predict(module, issued)
    result = MultitaskLoss(inventory(), ObjectiveSettings())(pred, labels, epoch=8, sampled=SampledCutoffs(1, 0))
    a, s, g = pred.heads.arrival, pred.heads.station, pred.heads.severe.logit.double()
    p, mu, sd = a.zero_logit.double().sigmoid(), a.mu.double(), a.sigma.double()
    q, m, sigma = s.zero_logit[0].double().sigmoid(), s.mu[0].double(), s.sigma[0].double()
    cdf = lambda x: .5 * torch.erfc(-x / math.sqrt(2))
    zero = p[0] + (1 - p[0]) * cdf((math.log(.5) - mu[0]) / sd[0])
    positive = (1 - p[1]) * (cdf((math.log(73.5) - mu[1]) / sd[1]) - cdf((math.log(72.5) - mu[1]) / sd[1]))
    density = (1 - q) / (2.75 * sigma * math.sqrt(2 * math.pi)) * (-.5 * ((math.log(2.75) - m) / sigma).square()).exp()
    bce = .5 * torch.log1p(g[0].exp()) + torch.log1p((-g[1]).exp())
    agreement = (g.sigmoid() - (1 - p) * cdf((mu - math.log(59.5)) / sd)).square()
    tm = (1 - p) * (mu + sd.square() / 2).exp()
    tv = (1 - p) * (2 * mu + 2 * sd.square()).exp() - tm.square()
    sm = (1 - q) * (m + sigma.square() / 2).exp()
    sv = (1 - q) * (2 * m + 2 * sigma.square()).exp() - sm.square()
    aggregate = (tv.sum() + .2 * (tv[0] * tv[1]).sqrt()) / 4
    mean_error = (sm - tm.mean()) / (sv.detach() + aggregate.detach() + 1).sqrt()
    log_error = (1 + sv).log() - (1 + aggregate).log()
    huber = lambda x: .5 * x.square() if abs(x.detach()) <= 1 else x.abs() - .5
    reference = (-.5 * (.5 * zero.log() + positive.log()) - .5 * density.log() + .25 * bce
                 + .025 * (.5 * agreement[0] + agreement[1]) + .1 * (huber(mean_error) + .1 * huber(log_error)))
    torch.testing.assert_close(result.total, reference, rtol=1e-10, atol=1e-10)
    params = tuple(module.parameters())
    actual = torch.autograd.grad(result.total, params, retain_graph=True)
    expected = torch.autograd.grad(reference, params)
    for observed, analytic in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, analytic, atol=2e-6, rtol=2e-6)
