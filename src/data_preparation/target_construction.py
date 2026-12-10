"""Independent retrospective target screening and station hierarchy lineage."""

import polars as pl

from .chronological_splitting import HOUR, TIMESTAMP, crossing_runs
from .temporal_features import calendar


TARGET_COLUMNS = [
    "source_row_number", "source_row_id", "train_number", "date_key_raw", "station_code", "station_zone",
    "station_mapped", "matched_schedule_source_row", "candidate_scheduled_arrival", "candidate_scheduled_departure",
    "candidate_reported_actual_arrival", "candidate_reported_actual_departure",
    "verified_actual_arrival_timestamp", "verified_actual_departure_timestamp",
    "arrival_observation_available_at", "departure_observation_available_at",
    "arrival_delay_raw", "arrival_delay_minutes", "departure_delay_raw", "departure_delay_minutes",
    "valid_reported_arrival_label", "valid_reported_departure_label",
    "independent_departure_provenance", "strict_historical_forecasting_eligible",
    "retrospective_arrival_timing_eligible", "retrospective_timing_first_exclusion",
]


def candidate_run_id():
    return pl.concat_str("train_number", "date_key_raw", separator="/").alias("candidate_run_id")


def severe_target(threshold):
    return pl.when("valid_reported_arrival_label").then(pl.col("arrival_delay_minutes") >= threshold).cast(pl.Int8).alias("severe_delay")


def train_targets(observations, routes, grid, threshold):
    rows = observations.select(TARGET_COLUMNS).with_columns(
        candidate_run_id(),
        grid.minutes("candidate_reported_actual_arrival").alias("_arrival_minute"),
        grid.minutes("candidate_scheduled_arrival").alias("_schedule_minute"),
    ).with_columns(
        grid.split_id("_arrival_minute").alias("_actual_split"),
        grid.split_id("_schedule_minute").alias("_scheduled_split"),
    )
    spanning = crossing_runs(rows)
    rows = (rows.join(spanning, on="candidate_run_id", how="left", maintain_order="left")
            .with_columns(pl.col("run_crosses_split").fill_null(False),
                          (pl.col("_actual_split") > 0).fill_null(False).alias("actual_in_supervised_grid"),
                          (pl.col("_scheduled_split") > 0).fill_null(False).alias("scheduled_in_supervised_grid"),
                          (pl.col("_actual_split") == pl.col("_scheduled_split")).fill_null(False).alias("common_partition")))
    rows = rows.with_columns(
        pl.when(~pl.col("retrospective_arrival_timing_eligible")).then(pl.lit("task2_timing_screen"))
        .when(~pl.col("actual_in_supervised_grid") & (pl.col("_actual_split") == 0)).then(pl.lit("context_only"))
        .when(~pl.col("actual_in_supervised_grid")).then(pl.lit("actual_outside_supervised_grid"))
        .when(~pl.col("scheduled_in_supervised_grid")).then(pl.lit("scheduled_outside_supervised_grid"))
        .when(~pl.col("common_partition")).then(pl.lit("actual_scheduled_partition_disagreement"))
        .when("run_crosses_split").then(pl.lit("candidate_run_crosses_boundary"))
        .otherwise(pl.lit("eligible")).alias("first_exclusion"),
        severe_target(threshold),
        grid.split_name("_actual_split").alias("candidate_actual_split"),
        grid.split_name("_scheduled_split").alias("candidate_scheduled_split"),
        (pl.col("_arrival_minute") // HOUR).cast(pl.Int16).alias("candidate_actual_hour"),
        (pl.col("_schedule_minute") // HOUR).cast(pl.Int16).alias("candidate_scheduled_hour"),
        pl.lit(None, dtype=TIMESTAMP).alias("prediction_cutoff"),
        pl.lit(None, dtype=pl.Int32).alias("forecast_lead_minutes"),
        pl.lit("task2_candidate_reported_actual_arrival").alias("target_timestamp_basis"),
        *calendar("candidate_scheduled_arrival", "scheduled_target_"),
    ).with_columns(
        (pl.col("first_exclusion") == "eligible").alias("target_candidate_eligible"),
        pl.when(pl.col("first_exclusion") == "eligible").then("candidate_actual_split").alias("split"),
    )
    return (rows.join(routes.select("schedule_row_number", "scheduled_dwell_minutes"), left_on="matched_schedule_source_row",
                      right_on="schedule_row_number", how="left", maintain_order="left")
            .drop("_actual_split", "_scheduled_split", "_arrival_minute", "_schedule_minute")
            .sort("source_row_number"))


def station_targets(visits, hour_column, view):
    membership = (visits.filter("target_candidate_eligible")
                  .select("station_code", "split", pl.col(hour_column).alias("target_hour"),
                          "source_row_number", "arrival_delay_minutes")
                  .sort("station_code", "target_hour", "source_row_number"))
    aggregate = (membership.group_by("station_code", "split", "target_hour")
                 .agg(pl.col("arrival_delay_minutes").sum().cast(pl.Int64).alias("target_delay_sum_minutes"),
                      pl.len().cast(pl.Int32).alias("eligible_observation_count"))
                 .with_columns((pl.col("target_delay_sum_minutes") / pl.col("eligible_observation_count")).alias("target_mean_minutes"),
                               pl.lit(True).alias("target_available"))
                 .sort("station_code", "target_hour"))
    return aggregate, membership.drop("arrival_delay_minutes").with_columns(pl.lit(view).alias("view"))
