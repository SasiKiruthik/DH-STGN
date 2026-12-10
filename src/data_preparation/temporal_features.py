"""Calendar values for an issue instant or conditional scheduled context."""

import math

import polars as pl


def calendar(timestamp, prefix=""):
    time = pl.col(timestamp)
    hour = time.dt.hour().cast(pl.Int8)
    day = (time.dt.weekday() - 1).cast(pl.Int8)
    return [
        hour.alias(prefix + "hour_of_day"),
        day.alias(prefix + "day_of_week"),
        (day >= 5).alias(prefix + "weekend"),
        (hour.cast(pl.Float64) * (2 * math.pi / 24)).sin().alias(prefix + "hour_sin"),
        (hour.cast(pl.Float64) * (2 * math.pi / 24)).cos().alias(prefix + "hour_cos"),
        (day.cast(pl.Float64) * (2 * math.pi / 7)).sin().alias(prefix + "day_sin"),
        (day.cast(pl.Float64) * (2 * math.pi / 7)).cos().alias(prefix + "day_cos"),
    ]
