"""Separate prediction/target loss entry point with no registered parameters."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..data.input_validation import require
from .hierarchical_consistency import aggregate_moments, consistency_terms, select_distribution
from .normalization import SampledCutoffs, update_scale
from .supervision_alignment import align_observations, gather_cohorts
from .task_objectives import arrival_nll, independent_departure_zero, severe_objectives, station_nll
from .training_weights import FAMILIES, VIEWS, TrainingWeights


TASK_WEIGHTS = {"arrival": 1., "station": 1., "independent_departure": 0., "severe_classification": .5,
                "hierarchy": .1, "severe_probability_consistency": .05}
HIERARCHY_WARMUP = {1: 0., 2: 0., 3: 0., 4: .02, 5: .04, 6: .06, 7: .08, 8: .1}
HOUR = FAMILIES[0]


@dataclass(frozen=True)
class ObjectiveSettings:
    rho: float = .1
    hierarchy_mode: str = "full"
    severe_agreement: bool = True
    station_view: str = "actual"

    def __post_init__(self):
        require(0 <= self.rho <= 1 and self.station_view in VIEWS, "Invalid hierarchy correlation or station view")
        require(self.hierarchy_mode in ("full", "off", "mean_only", "plain_mean"), "Unknown hierarchy sensitivity")

    @classmethod
    def from_config(cls, design, training):
        accepted = {"cohort_view": "actual", "require_complete_cohort": True, "correlation": .1,
                    "correlation_range": [0., 1.], "variance_coefficient": .1, "variance_floor_minutes_squared": 1.,
                    "huber_delta": 1., "stop_gradient_mean_denominator": True}
        require(design["hierarchical_loss"] == accepted and training["loss_weights"] == TASK_WEIGHTS
                and training["hierarchy_epoch_weights"] == HIERARCHY_WARMUP
                and training["sampling"]["train_family_weights"] == dict.fromkeys(FAMILIES, .5)
                and training["sampling"]["primary_station_view"] == "actual",
                "Loss configuration differs from the accepted Task 7 objective")
        return cls(accepted["correlation"])

    def coefficients(self, epoch):
        require(type(epoch) is int and epoch >= 1, "Epoch must be a one-based integer")
        return TASK_WEIGHTS | {
            "hierarchy": 0. if self.hierarchy_mode == "off" else HIERARCHY_WARMUP[min(epoch, 8)],
            "severe_probability_consistency": .05 if self.severe_agreement else 0.,
        }

    @property
    def variance_coefficient(self):
        return .1 if self.hierarchy_mode in ("full", "off") else 0.


@dataclass(frozen=True)
class ObjectiveResult:
    total: Tensor
    normalized: dict
    weighted: dict
    numerators: dict
    denominators: dict
    valid_counts: dict
    scales: dict


def normalize_objectives(numerators, valid_counts, inventory, sampled, settings, epoch, departure):
    """Sum graph numerators before normalization, or apply the same scales separately."""
    coefficients = settings.coefficients(epoch)
    normalized = dict.fromkeys(TASK_WEIGHTS, departure)
    departure_key = ("independent_departure", "reported_delay")
    denominators, scales = {departure_key: 0.}, {departure_key: 0.}
    for (task, stratum), numerator in numerators.items():
        family = stratum if stratum in FAMILIES else HOUR
        source = "severe" if task in ("severe_classification", "severe_probability_consistency") else task
        denominator = inventory.strata[source, stratum].denominator
        scale = update_scale(len(inventory.cutoffs[family]), sampled.for_family(family), denominator)
        denominators[task, stratum] = denominator
        scales[task, stratum] = scale
        normalized[task] = normalized[task] + numerator * scale * (.5 if task in
            ("arrival", "severe_classification", "severe_probability_consistency") else 1.)
    weighted = {task: value * coefficients[task] for task, value in normalized.items()}
    return ObjectiveResult(sum(weighted.values()), normalized, weighted, numerators | {departure_key: departure},
                           denominators, valid_counts | {departure_key: 0}, scales)


class MultitaskLoss:
    """Task 13 loss. Predictions and retrospective supervision are separate arguments."""

    def __init__(self, inventory: TrainingWeights, settings: ObjectiveSettings):
        self.inventory = inventory
        self.settings = settings

    def align(self, predictions, supervision, sampled):
        issued, heads = predictions.issued, predictions.heads
        sampled.validate(self.inventory, issued.identities)
        require(heads.arrival.mu.shape == heads.severe.logit.shape == heads.severe.arrival_probability.shape
                == (len(issued.train),) and heads.station.mu.shape == (len(issued.station),),
                "Head predictions differ from issued forecast dimensions")
        return align_observations(issued, supervision, heads.arrival.mu.device, self.settings.station_view)

    def cohorts(self, predictions, supervision, aligned):
        return gather_cohorts(predictions.issued, supervision, aligned, predictions.heads.arrival.mu.device,
                              self.settings.station_view)

    def observation_losses(self, heads, aligned):
        arrival = arrival_nll(heads.arrival, aligned.arrival.prediction_rows, aligned.arrival.targets)
        station = station_nll(heads.station, aligned.station.prediction_rows, aligned.station.targets)
        classification, agreement = severe_objectives(heads.severe, aligned.severe.prediction_rows, aligned.severe.targets)
        return arrival, station, classification, agreement

    def weights(self, issued, aligned, cohorts):
        parts = {}
        for name in ("arrival", "severe", "station", "hierarchy"):
            rows = cohorts if name == "hierarchy" else getattr(aligned, name)
            source = rows.sample_indices
            families = tuple(identity.family for identity in issued.identities)
            training = torch.tensor([identity.split == "train" for identity in issued.identities],
                                    device=source.device, dtype=torch.bool)
            require(bool(training[source].all()), "Context snapshots must have no eligible training labels")
            if name in ("arrival", "severe"):
                for family in FAMILIES:
                    family_mask = torch.tensor([value == family for value in families], device=source.device)
                    keep = family_mask[source]
                    parts[name, family] = keep, self.inventory.strata[name, family].lookup(
                        rows.source_keys[keep.cpu().numpy()], device=source.device)
            else:
                view = self.settings.station_view
                require(all(families[sample] == HOUR for sample in source.unique().tolist()),
                        "Station and hierarchy objectives require hourly snapshots")
                parts[name, view] = None, self.inventory.strata[name, view].lookup(rows.source_keys, device=source.device)
        return parts

    def hierarchy_moments(self, heads, cohorts):
        train = select_distribution(heads.arrival, cohorts.train_rows).latent_moments()
        station = select_distribution(heads.station, cohorts.station_rows).latent_moments()
        return station, aggregate_moments(train, cohorts.group_indices, cohorts.counts, self.settings.rho)

    def hierarchy_terms(self, station, aggregate):
        return consistency_terms(station, aggregate, normalize_mean=self.settings.hierarchy_mode != "plain_mean")

    def reduce(self, heads, losses, parts, hierarchy, epoch, sampled):
        arrival, station, classification, agreement = losses
        losses = {"arrival": arrival, "station": station, "severe_classification": classification,
                  "severe_probability_consistency": agreement,
                  "hierarchy": hierarchy.combined(self.settings.variance_coefficient)}
        numerators, valid_counts = {}, {}
        for task, values in losses.items():
            classification_task = task in ("severe_classification", "severe_probability_consistency")
            source = "severe" if classification_task else task
            for stratum in (FAMILIES if classification_task or task == "arrival" else (self.settings.station_view,)):
                selection, weights = parts[source, stratum]
                selected = values if selection is None else values[selection]
                numerators[task, stratum] = (selected * weights).sum()
                valid_counts[task, stratum] = len(weights)
        return normalize_objectives(numerators, valid_counts, self.inventory, sampled, self.settings, epoch,
                                    independent_departure_zero(heads.departure))

    def __call__(self, predictions, supervision, *, epoch: int, sampled: SampledCutoffs):
        aligned = self.align(predictions, supervision, sampled)
        cohorts = self.cohorts(predictions, supervision, aligned)
        parts = self.weights(predictions.issued, aligned, cohorts)
        heads = predictions.heads
        losses = self.observation_losses(heads, aligned)
        hierarchy = self.hierarchy_terms(*self.hierarchy_moments(heads, cohorts))
        return self.reduce(heads, losses, parts, hierarchy, epoch, sampled)
