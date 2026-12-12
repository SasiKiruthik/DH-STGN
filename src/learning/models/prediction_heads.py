"""The four prediction heads in RSTGCN reported-delay mode."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..data.input_validation import require
from .delay_distributions import DelayInterval, DelayMoments, HurdleLogNormal
from .unified_dwell import ScheduledTiming, unified_dwell


@dataclass(frozen=True)
class ReportedDeparture:
    distribution: HurdleLogNormal
    additional_dwell: Tensor
    schedule: ScheduledTiming
    independent_departure_provenance: Tensor
    independent_dwell_valid: Tensor

    @property
    def reported_departure_label_available(self):
        """Observation availability belongs to the separately retrieved supervision."""
        return None

    def candidate_timing(self, arrival_delay: Tensor):
        """ETA and ETD are relative to the issue cutoff, with separate validity masks."""
        return unified_dwell(self.schedule, arrival_delay)


class ReportedDepartureHead(nn.Module):
    """Keep the permanent dwell interface with a fixed zero residual."""

    def __init__(self, config):
        super().__init__()
        require(config["mode"] == "reported_delay" and config["fallback_additional_dwell_minutes"] == 0,
                "Only the accepted RSTGCN reported-delay mode is enabled")

    def forward(self, arrival: HurdleLogNormal, schedule: ScheduledTiming):
        unavailable = torch.zeros_like(arrival.zero_logit, dtype=torch.bool)
        return ReportedDeparture(arrival, torch.zeros_like(arrival.zero_logit), schedule, unavailable, unavailable)


@dataclass(frozen=True)
class SevereDelay:
    logit: Tensor
    arrival_probability: Tensor

    @property
    def probability(self):
        return self.logit.sigmoid()


@dataclass(frozen=True)
class HeadSummaries:
    arrival_latent: DelayMoments
    station_latent: DelayMoments
    departure_latent: DelayMoments
    arrival_reported_interval: DelayInterval
    station_interval: DelayInterval
    departure_reported_interval: DelayInterval


@dataclass(frozen=True)
class HeadPredictions:
    arrival: HurdleLogNormal
    station: HurdleLogNormal
    departure: ReportedDeparture
    severe: SevereDelay
    interval_quantiles: tuple[float, float]

    def summarize(self):
        lower, upper = self.interval_quantiles
        arrival = self.arrival.latent_moments()
        reported = self.arrival.interval(lower, upper, reported=True)
        return HeadSummaries(arrival, self.station.latent_moments(), arrival, reported,
                             self.station.interval(lower, upper), reported)


class PredictionHeads(nn.Module):
    def __init__(self, design):
        super().__init__()
        config = design["heads"]
        width = design["hidden_dim"]
        self.arrival = nn.Linear(width, 3)
        self.station = nn.Linear(width, 3)
        self.departure = ReportedDepartureHead(config["train_departure"])
        self.severe = nn.Linear(width, 1)
        self.interval_quantiles = tuple(config["interval_quantiles"])
        severity = config["severe_delay"]
        require(severity["threshold_reported_minutes_inclusive"] == 60
                and severity["threshold_latent_minutes"] == 59.5, "Severe thresholds differ from the accepted heads")
        self.severe_threshold = severity["threshold_latent_minutes"]

    def forward(self, train: Tensor, station: Tensor, schedule: ScheduledTiming):
        arrival = HurdleLogNormal.from_raw(self.arrival(train))
        return HeadPredictions(
            arrival,
            HurdleLogNormal.from_raw(self.station(station)),
            self.departure(arrival, schedule),
            SevereDelay(self.severe(train).squeeze(-1), arrival.survival_above_positive(self.severe_threshold)),
            self.interval_quantiles,
        )
