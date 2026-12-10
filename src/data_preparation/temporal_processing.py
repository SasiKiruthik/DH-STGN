"""Construct explicitly conditional wall times and preserve clock diagnostics."""

from datetime import datetime, time, timedelta
from functools import lru_cache


MINUTES_PER_DAY = 1440


def unwrap_clock(clock, previous=None):
    """Place a scheduled clock at its earliest offset at or after the prior clock."""
    if previous is None:
        return clock
    return previous + (clock - previous) % MINUTES_PER_DAY


def scheduled_offsets(clock_pairs):
    """Yield candidate schedule offsets in supplied order, stopping at a broken clock chain."""
    previous = None
    supported = True
    for arrival, departure in clock_pairs:
        supported = supported and arrival is not None and departure is not None
        if not supported:
            yield None, None
            continue
        arrival_offset = unwrap_clock(arrival, previous)
        departure_offset = unwrap_clock(departure, arrival_offset)
        yield arrival_offset, departure_offset
        previous = departure_offset


@lru_cache(maxsize=128)
def midnight(date_key):
    return datetime.combine(date_key, time())


def wall_time(date_key, offset):
    if date_key is None or offset is None:
        return None
    try:
        return midnight(date_key) + timedelta(minutes=offset)
    except OverflowError:
        return None


def clock_difference(scheduled, reported, label):
    """Signed clock subtraction and a modulo-day test against the original label."""
    if scheduled is None or reported is None:
        return None, None, None
    difference = reported - scheduled
    residue = difference % MINUTES_PER_DAY
    return difference, residue, None if label is None else (difference - label) % MINUTES_PER_DAY


def candidate_actual(scheduled_timestamp, reported_label, residual):
    """Support only clock-congruent signed labels of less than one day."""
    if scheduled_timestamp is None or residual != 0 or reported_label is None:
        return None
    if abs(reported_label) >= MINUTES_PER_DAY:
        return None
    try:
        return scheduled_timestamp + timedelta(minutes=reported_label)
    except OverflowError:
        return None
