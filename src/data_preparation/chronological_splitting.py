"""The approved half-open hour grid and retrospective supervision intervals."""

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl


PARTITIONS = ("context", "train", "validation", "test")
SUPERVISED = PARTITIONS[1:]
TIMESTAMP = pl.Datetime("ms")
HOUR = 60


@dataclass(frozen=True)
class Grid:
    origin: datetime
    ends: tuple[int, ...]
    horizons: tuple[int, ...]

    @classmethod
    def from_config(cls, config):
        dates = [(datetime.fromisoformat(a), datetime.fromisoformat(b)) for a, b in config["splits"].values()]
        origin = dates[0][0]
        if tuple(config["splits"]) != PARTITIONS or any(b <= a for a, b in dates):
            raise ValueError("Invalid chronological partitions")
        if any(a[1] != b[0] for a, b in zip(dates, dates[1:])):
            raise ValueError("Partitions must be contiguous")
        ends = tuple(int((b - origin).total_seconds() // 60) for _, b in dates)
        if tuple(np.diff((0, *ends))) != (10080, 23160, 3240, 6720):
            raise ValueError("Unexpected retrospective split lengths")
        if origin != datetime(2024, 9, 1) or config["station_horizons_hours"] != [1, 2, 3]:
            raise ValueError("Unexpected retrospective grid or horizons")
        return cls(origin, ends, tuple(config["station_horizons_hours"]))

    @property
    def hours(self):
        return self.ends[-1] // HOUR

    @property
    def origin_ms(self):
        return int((self.origin - datetime(1970, 1, 1)).total_seconds() * 1000)

    def minutes(self, timestamp):
        value = pl.col(timestamp) if isinstance(timestamp, str) else timestamp
        return ((value.cast(TIMESTAMP).cast(pl.Int64) - self.origin_ms) // 60000).cast(pl.Int32)

    def timestamp(self, minute):
        value = pl.col(minute) if isinstance(minute, str) else minute
        return (value.cast(pl.Int64) * 60000 + self.origin_ms).cast(TIMESTAMP)

    def split_id(self, minute):
        value = pl.col(minute) if isinstance(minute, str) else minute
        expr = pl.when(value < 0).then(-1)
        for index, upper in enumerate(self.ends):
            expr = expr.when(value < upper).then(index)
        return pl.when(value.is_null()).then(None).otherwise(expr.otherwise(-1)).cast(pl.Int8)

    def split_name(self, split_id):
        value = pl.col(split_id) if isinstance(split_id, str) else split_id
        return value.replace_strict(dict(enumerate(PARTITIONS)), default=None, return_dtype=pl.String)

    def cutoff_index(self):
        result = pl.DataFrame({"cutoff_hour": pl.Series(np.arange(self.hours), dtype=pl.Int16)})
        minute = pl.col("cutoff_hour").cast(pl.Int32) * HOUR
        return result.with_columns(
            self.timestamp(minute).alias("prediction_cutoff"),
            self.split_name(self.split_id(minute)).alias("split"),
        )

    def intervals(self):
        rows, excluded = [], []
        for split, left, right in zip(PARTITIONS, (0, *self.ends[:-1]), self.ends, strict=True):
            if split == "context":
                continue
            for cutoff in range(left, right, HOUR):
                for horizon in self.horizons:
                    start = cutoff + (horizon - 1) * HOUR
                    end = start + HOUR
                    if end > right:
                        excluded.append((split, cutoff, horizon))
                        continue
                    rows.append((split, cutoff // HOUR, horizon, start // HOUR))
        indexes = pl.DataFrame(rows, schema={"split": pl.String, "cutoff_hour": pl.Int16,
                                               "horizon_hours": pl.Int8, "target_hour": pl.Int16}, orient="row")
        target = pl.col("target_hour").cast(pl.Int32) * HOUR
        return indexes.with_columns(
            self.timestamp(pl.col("cutoff_hour").cast(pl.Int32) * HOUR).alias("prediction_cutoff"),
            self.timestamp(target).alias("target_interval_start"),
            self.timestamp(target + HOUR).alias("target_interval_end"),
        ), excluded

    def bounds(self):
        return {
            name: {"start_inclusive": (self.origin + timedelta(minutes=left)).isoformat(),
                   "end_exclusive": (self.origin + timedelta(minutes=right)).isoformat(),
                   "hours": (right - left) // HOUR}
            for name, left, right in zip(PARTITIONS, (0, *self.ends[:-1]), self.ends, strict=True)
        }


def crossing_runs(rows):
    """Find candidate runs with known candidate timing on both sides of a boundary."""
    return (rows.group_by("candidate_run_id")
            .agg(pl.min_horizontal(pl.col("_actual_split").min(), pl.col("_scheduled_split").min()).alias("first"),
                 pl.max_horizontal(pl.col("_actual_split").max(), pl.col("_scheduled_split").max()).alias("last"))
            .filter(pl.col("first") != pl.col("last"))
            .select("candidate_run_id", pl.lit(True).alias("run_crosses_split")))
