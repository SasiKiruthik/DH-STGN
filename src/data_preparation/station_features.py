"""Hourly station history, trailing contexts and separate baseline channels."""

import numpy as np
import polars as pl

from .chronological_splitting import HOUR


def hourly_arrivals(events, threshold):
    return (events.with_columns((pl.col("event_minute") // HOUR).cast(pl.Int16).alias("history_hour"))
            .group_by("station_code", "history_hour")
            .agg(pl.col("delay").sum().cast(pl.Int64).alias("arrival_sum_minutes"),
                 pl.col("delay").mean().alias("arrival_mean_minutes"),
                 pl.col("delay").std(ddof=0).alias("arrival_std_minutes"),
                 pl.col("delay").max().alias("arrival_max_minutes"),
                 pl.col("delay").median().alias("arrival_median_minutes"),
                 pl.len().cast(pl.Int32).alias("arrival_count"),
                 pl.col("candidate_run_id").n_unique().cast(pl.Int32).alias("train_run_count"),
                 (pl.col("delay") > 0).mean().alias("delayed_ratio"),
                 (pl.col("delay") >= threshold).mean().alias("severe_ratio"))
            .with_columns(pl.lit(True).alias("has_observations"))
            .sort("station_code", "history_hour"))


def lag(values, hours, empty):
    result = np.full_like(values, empty)
    if hours < values.shape[1]:
        result[:, hours:] = values[:, :-hours]
    return result


def trailing(values, hours):
    pref = np.pad(np.cumsum(values, axis=1), ((0, 0), (1, 0)))
    cutoff = np.arange(values.shape[1])
    return pref[:, cutoff] - pref[:, np.maximum(0, cutoff - hours)]


def weighted_mean(sums, counts):
    return np.divide(sums, counts, out=np.full(sums.shape, np.nan, dtype=np.float64), where=counts > 0)


def context_columns(totals, counts, neighbours_total, neighbours_count, runs, delayed, severe, lags, windows):
    avg = weighted_mean(totals, counts)
    neighbor_counts = lag(neighbours_count, 1, 0)
    columns = {
        "previous_hour_train_run_count": lag(runs, 1, 0).astype(np.int32),
        "previous_hour_delayed_ratio": lag(delayed, 1, np.nan),
        "previous_hour_severe_ratio": lag(severe, 1, np.nan),
        "neighbor_previous_hour_mean_minutes": weighted_mean(lag(neighbours_total, 1, 0), neighbor_counts),
        "neighbor_previous_hour_count": neighbor_counts.astype(np.int32),
        "neighbor_previous_hour_has_history": neighbor_counts > 0,
    }
    for hours in lags:
        n = lag(counts, hours, 0)
        columns.update({f"lag_{hours}h_mean_minutes": lag(avg, hours, np.nan),
                        f"lag_{hours}h_count": n.astype(np.int32), f"lag_{hours}h_has_history": n > 0})
    for hours in windows:
        n = trailing(counts, hours)
        columns.update({f"rolling_{hours}h_mean_minutes": weighted_mean(trailing(totals, hours), n),
                        f"rolling_{hours}h_count": n.astype(np.int32),
                        f"rolling_{hours}h_valid_hours": trailing(counts > 0, hours).astype(np.int16),
                        f"rolling_{hours}h_has_history": n > 0})
    return columns


def grid_array(rows, dims, hour, value, fill, dtype):
    result = np.full(dims, fill, dtype=dtype)
    result[rows["station_index"].to_numpy(), rows[hour].to_numpy()] = rows[value].to_numpy()
    return result


def station_feature_blocks(hourly, stations, adjacency, slots, grid, config, index):
    station_keys = stations.select("station_code", "station_index")
    hist = hourly.join(station_keys, on="station_code", how="inner")
    slot_rows = slots.join(station_keys, on="station_code", how="inner")
    dims = (stations.height, grid.hours)
    totals = grid_array(hist, dims, "history_hour", "arrival_sum_minutes", 0, np.int64)
    counts = grid_array(hist, dims, "history_hour", "arrival_count", 0, np.int32)
    runs = grid_array(hist, dims, "history_hour", "train_run_count", 0, np.int32)
    delayed = grid_array(hist, dims, "history_hour", "delayed_ratio", np.nan, np.float32)
    severe = grid_array(hist, dims, "history_hour", "severe_ratio", np.nan, np.float32)
    neighbour_totals, neighbour_counts = adjacency @ totals, adjacency @ counts
    shape = (stations.height, 24)
    template_count = grid_array(slot_rows, shape, "hour_of_day", "template_departure_slots", 0, np.int32)
    template_headway = grid_array(slot_rows, shape, "hour_of_day", "template_headway_minutes", np.nan, np.float64)
    clock = index["hour_of_day"].to_numpy()
    base = index.select("cutoff_hour", "prediction_cutoff", "split")
    for start in range(0, stations.height, config["station_block_size"]):
        stop = min(stations.height, start + config["station_block_size"])
        part = slice(start, stop)
        subset = stations.slice(start, stop - start).select("station_code", "station_zone", "station_degree")
        keys = subset.join(base, how="cross", maintain_order="left_right")
        lagged = context_columns(totals[part], counts[part], neighbour_totals[part], neighbour_counts[part],
                                 runs[part], delayed[part], severe[part],
                                 config["station_lags_hours"], config["station_windows_hours"])
        lagged.update(template_departure_slots=template_count[part][:, clock],
                      template_headway_minutes=template_headway[part][:, clock])
        yield keys.hstack(pl.DataFrame({name: values.reshape(-1) for name, values in lagged.items()}, nan_to_null=True))


def baseline_features(hourly, departure_events, slots, grid):
    minute = pl.col("history_hour").cast(pl.Int32) * HOUR
    dep = (departure_events.with_columns((pl.col("event_minute") // HOUR).cast(pl.Int16).alias("history_hour"))
           .group_by("station_code", "history_hour")
           .agg(pl.col("delay").mean().alias("hourly_mean_departure_delay_minutes"),
                pl.col("delay").sum().cast(pl.Int64).alias("hourly_total_departure_delay_minutes"),
                pl.len().cast(pl.Int32).alias("departure_count")))
    arr = hourly.select(
        "station_code", "history_hour", "arrival_count",
        pl.col("arrival_mean_minutes").alias("hourly_mean_arrival_delay_minutes"),
        pl.col("arrival_sum_minutes").alias("hourly_total_arrival_delay_minutes"),
    )
    completed = (arr.join(dep, on=["station_code", "history_hour"], how="full", coalesce=True)
                 .with_columns((pl.col("history_hour") % 24).cast(pl.Int8).alias("hour_of_day"),
                               grid.timestamp(minute).alias("history_interval_start"),
                               grid.timestamp(minute + HOUR).alias("available_from"),
                               grid.split_name(grid.split_id(minute + HOUR)).alias("split"),
                               pl.col("arrival_count").fill_null(0), pl.col("departure_count").fill_null(0))
                 .join(slots.select("station_code", "hour_of_day", "template_headway_minutes"),
                       on=["station_code", "hour_of_day"], how="left")
                 .sort("station_code", "history_hour"))
    return completed
