"""Permanent departure arithmetic on supported dated or relative clocks."""

from dataclasses import dataclass, fields, replace

import torch
from torch import Tensor

from ..data.input_validation import require
from .delay_distributions import HurdleLogNormal


@dataclass(frozen=True)
class ScheduledTiming:
    """Candidate minutes on one unwrapped clock, with separate endpoint masks."""

    arrival: Tensor
    departure: Tensor
    dwell: Tensor
    arrival_anchor: Tensor
    departure_anchor: Tensor
    terminal: Tensor
    terminal_known: Tensor

    def to(self, device):
        return replace(self, **{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    @classmethod
    def cat(cls, timings):
        return cls(**{f.name: torch.cat([getattr(timing, f.name) for timing in timings]) for f in fields(cls)})


@dataclass(frozen=True)
class DwellTiming:
    scheduled_dwell: Tensor
    actual_dwell: Tensor
    additional_dwell: Tensor
    departure_delay: Tensor
    candidate_eta: Tensor
    candidate_etd: Tensor
    scheduled_dwell_valid: Tensor
    timing_valid: Tensor
    eta_valid: Tensor
    etd_valid: Tensor
    terminal: Tensor
    terminal_known: Tensor


def unified_dwell(schedule: ScheduledTiming, arrival_delay: Tensor, *, actual_dwell: Tensor | None = None):
    """Evaluate the permanent identity. Omitting actual dwell fixes the residual at zero."""
    require(all(getattr(schedule, f.name).shape == arrival_delay.shape
                and getattr(schedule, f.name).device == arrival_delay.device for f in fields(schedule)),
            "Timing inputs must align with forecast rows")
    arrival_anchor = schedule.arrival_anchor & torch.isfinite(schedule.arrival)
    ordered = (arrival_anchor & schedule.departure_anchor & torch.isfinite(schedule.departure)
               & (schedule.departure >= schedule.arrival))
    dwell_valid = torch.zeros_like(ordered)
    dwell_valid[ordered] = (torch.isfinite(schedule.dwell[ordered]) & (schedule.dwell[ordered] >= 0)
                            & ((schedule.departure[ordered] - schedule.arrival[ordered]) == schedule.dwell[ordered]))
    timing_valid = dwell_valid & schedule.terminal_known & ~schedule.terminal
    duration = schedule.dwell if actual_dwell is None else actual_dwell
    require(duration.shape == arrival_delay.shape and duration.device == arrival_delay.device,
            "Actual dwell must align with forecast rows")
    actual_valid = timing_valid & torch.isfinite(duration) & (duration >= 0)
    eta_valid = arrival_anchor & torch.isfinite(arrival_delay)
    etd_valid = eta_valid & actual_valid
    delta = torch.zeros_like(arrival_delay)
    if actual_dwell is not None:
        delta[actual_valid] = duration[actual_valid] - schedule.dwell[actual_valid]
    departure_delay = arrival_delay if actual_dwell is None else arrival_delay + delta
    eta, etd = torch.zeros_like(arrival_delay), torch.zeros_like(arrival_delay)
    eta[eta_valid] = schedule.arrival[eta_valid] + arrival_delay[eta_valid]
    etd[etd_valid] = eta[etd_valid] + duration[etd_valid]
    return DwellTiming(schedule.dwell.masked_fill(~dwell_valid, 0), duration.masked_fill(~actual_valid, 0),
                       delta, departure_delay, eta, etd, dwell_valid, timing_valid,
                       eta_valid, etd_valid, schedule.terminal, schedule.terminal_known)


def conditional_dwell_distribution(raw: Tensor, arrival_delay: Tensor):
    """Future mode parameterization for paired synthetic checks and an approved future adapter."""
    require(raw.shape == (*arrival_delay.shape, 4), "Conditional dwell requires four scores per paired arrival")
    scores = raw if raw.dtype == torch.float64 else raw.float()
    a, b, c, dependence = scores.unbind(dim=-1)
    return HurdleLogNormal(12 * (a / 12).tanh(),
                          1.5 + 4.5 * (b / 4.5).tanh() + dependence.tanh() * (arrival_delay / 60).tanh(),
                          .1 + 1.15 * c.sigmoid())
