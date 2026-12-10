"""Causal event proxies and expanding or trailing train history."""

from bisect import insort
from collections import deque

import numpy as np
import polars as pl

from .spatial_features import ROUTE_CONTEXT
from .target_construction import candidate_run_id


HISTORY_COLUMNS = [
    "source_row_number", "train_number", "date_key_raw", "date_key", "station_code",
    "station_mapped", "valid_station_identifier", "valid_train_identifier", "record_width_valid",
    "matched_schedule_source_row", "arrival_delay_minutes", "departure_delay_minutes",
    "valid_reported_arrival_label", "valid_reported_departure_label",
    "reported_actual_arrival_clock_minute", "reported_actual_departure_clock_minute",
]
def history_events(observations, routes, grid, event):
    """Use row-local evidence and the ordered static route, never full-run masks."""
    clock = f"reported_actual_{event}_clock_minute"
    label = f"{event}_delay_minutes"
    offset = f"candidate_{event}_offset_minutes"
    data = (observations.select(HISTORY_COLUMNS)
            .join(routes.select("schedule_row_number", "route_position", offset), left_on="matched_schedule_source_row",
                  right_on="schedule_row_number", how="inner")
            .filter(pl.col("station_mapped") & pl.col("valid_station_identifier") & pl.col("valid_train_identifier")
                    & pl.col("record_width_valid") & pl.col("route_position").is_not_null()
                    & pl.col("date_key").is_not_null() & pl.col(f"valid_reported_{event}_label")
                    & (pl.col(label).abs() < 1440) & ((pl.col(offset) + pl.col(label)) % 1440 == pl.col(clock)))
            .with_columns(candidate_run_id(), (grid.minutes("date_key") + pl.col(offset) + pl.col(label)).alias("event_minute"))
            .select("source_row_number", "train_number", "candidate_run_id", "station_code",
                    "matched_schedule_source_row", "route_position", "event_minute", pl.col(label).cast(pl.Int32).alias("delay"))
            .sort("event_minute", "source_row_number")
            .unique(["candidate_run_id", "route_position"], keep="first", maintain_order=True))
    return data.filter((pl.col("event_minute") >= 0) & (pl.col("event_minute") < grid.ends[-1]))


def delay_changes(events):
    predecessors = events.select(
        "candidate_run_id", (pl.col("route_position") + 1).alias("route_position"),
        pl.col("event_minute").alias("_prior_minute"), pl.col("delay").alias("_prior_delay"),
    )
    return (events.join(predecessors, on=["candidate_run_id", "route_position"], how="left", maintain_order="left")
            .with_columns(pl.when(pl.col("_prior_minute") < pl.col("event_minute"))
                          .then(pl.col("delay") - pl.col("_prior_delay")).alias("delay_change"))
            .drop("_prior_minute", "_prior_delay"))


def sums(values):
    return np.r_[0.0, np.cumsum(values, dtype=np.float64)]


def mean(values, counts):
    return np.divide(values, counts, out=np.full(values.shape, np.nan, dtype=np.float64), where=counts > 0)


def std(sums_sq, means, counts):
    return np.sqrt(np.maximum(mean(sums_sq, counts) - means ** 2, 0))


def expanding_median(delays):
    sorted_values = []
    result = np.empty(len(delays))
    for i, value in enumerate(delays):
        insort(sorted_values, value)
        result[i] = (sorted_values[i // 2] + sorted_values[(i + 1) // 2]) / 2
    return result


def rolling_max(values, starts):
    active = deque()
    result = np.empty(len(values), dtype=np.int32)
    for i, value in enumerate(values):
        while active and active[0] < starts[i]:
            active.popleft()
        while active and values[active[-1]] <= value:
            active.pop()
        active.append(i)
        result[i] = values[active[0]]
    return result


def train_statistics(minutes, delays, changes, windows, severe):
    """Sorted primitive arrays with a snapshot immediately after each minute."""
    counts = np.arange(1, len(minutes) + 1)
    cutoff = minutes + 1
    values = delays.astype(np.float64)
    total, squares, severe_total = sums(values), sums(values ** 2), sums(values >= severe)
    previous = np.r_[np.nan, values[:-1]]
    means = mean(total[1:], counts)
    change_valid = np.isfinite(changes)
    change = np.where(change_valid, changes, 0)
    change_count = np.cumsum(change_valid)
    change_mean = mean(sums(change)[1:], change_count)
    change_latest = np.maximum.accumulate(np.where(change_valid, counts, 0))
    result = {
        "historical_arrival_count": counts.astype(np.int32),
        "latest_arrival_delay_minutes": values, "previous_arrival_delay_minutes": previous,
        "since_latest_minutes": (cutoff - minutes).astype(np.int32),
        "historical_mean_minutes": means, "historical_std_minutes": std(squares[1:], means, counts),
        "historical_max_minutes": np.maximum.accumulate(delays), "historical_median_minutes": expanding_median(delays),
        "historical_delayed_ratio": mean(sums(values > 0)[1:], counts), "historical_severe_ratio": mean(severe_total[1:], counts),
        "delay_change_count": change_count.astype(np.int32),
        "previous_delay_change_minutes": np.r_[np.nan, changes][change_latest],
        "positive_delay_accumulation_minutes": np.where(change_count, sums(np.maximum(change, 0))[1:], np.nan),
        "negative_delay_recovery_minutes": np.where(change_count, sums(np.maximum(-change, 0))[1:], np.nan),
        "delay_change_mean_minutes": change_mean, "delay_change_std_minutes": std(sums(change ** 2)[1:], change_mean, change_count),
    }
    for hours in windows:
        start = np.searchsorted(minutes, cutoff - 60 * hours, side="left")
        count = counts - start
        avg = mean(total[1:] - total[start], count)
        prefix = f"rolling_{hours}h"
        result.update({f"{prefix}_mean_minutes": avg,
                       f"{prefix}_std_minutes": std(squares[1:] - squares[start], avg, count),
                       f"{prefix}_max_minutes": rolling_max(delays, start), f"{prefix}_count": count.astype(np.int32),
                       f"{prefix}_severe_ratio": mean(severe_total[1:] - severe_total[start], count)})
    return result


def train_feature_blocks(events, routes, grid, windows, severe):
    enriched = delay_changes(events).sort("train_number", "event_minute", "source_row_number")
    for train in enriched.partition_by("train_number", maintain_order=True):
        minutes = train["event_minute"].to_numpy()
        selected = np.r_[minutes[1:] != minutes[:-1], True] & (minutes + 1 < grid.ends[-1])
        if not selected.any():
            continue
        arrays = train_statistics(minutes, train["delay"].to_numpy(), train["delay_change"].to_numpy(), windows, severe)
        context = train.select("train_number", "candidate_run_id", pl.col("station_code").alias("current_station_code"),
                               pl.col("source_row_number").alias("latest_source_row_number"), "matched_schedule_source_row")
        yield (context.hstack(pl.DataFrame({"cutoff_minute": minutes + 1, **arrays}, nan_to_null=True))
               .filter(pl.Series(selected))
               .with_columns(grid.timestamp("cutoff_minute").alias("prediction_cutoff"),
                             grid.split_name(grid.split_id("cutoff_minute")).alias("split"))
               .select("train_number", "prediction_cutoff", "split", "candidate_run_id", "current_station_code",
                       "latest_source_row_number", "matched_schedule_source_row", *arrays))


def attach_route_context(block, routes):
    return block.join(routes.select("schedule_row_number", *ROUTE_CONTEXT),
                      left_on="matched_schedule_source_row", right_on="schedule_row_number",
                      how="left", maintain_order="left")
