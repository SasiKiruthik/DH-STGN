"""Issue scheduled occurrence queries first and join immutable labels separately."""

import polars as pl

from src.data_preparation.feature_validation import require


FAMILIES = ("hourly_joint", "event_driven")
LABEL_FIELDS = ("source_row_number", "source_row_id", "arrival_delay_minutes", "departure_delay_minutes",
                "valid_reported_departure_label", "independent_departure_provenance", "severe_delay",
                "candidate_reported_actual_arrival", "candidate_actual_hour", "candidate_scheduled_hour")


def forecast_queries(updates, routes, runs, grid, family):
    """Expand only active occurrence queries and retain issues with unavailable outcomes."""
    states = updates.lazy().select("update_index", "run_index", "service_index", "source_row_number",
                                   "matched_schedule_source_row", "origin_minute", "state_start", "active_until")
    start = grid.ends[0]
    if family == "hourly_joint":
        states = (states.with_columns(((pl.max_horizontal("state_start", pl.lit(start)) + 59) // 60 * 60).alias("_hour_start"))
                  .filter(pl.col("_hour_start") < pl.col("active_until"))
                  .with_columns(pl.int_ranges("_hour_start", "active_until", step=60, dtype=pl.Int32).alias("cutoff_minute"))
                  .explode("cutoff_minute").drop("_hour_start"))
    elif family == "event_driven":
        states = states.filter(pl.col("state_start") >= start).with_columns(pl.col("state_start").alias("cutoff_minute"))
    else:
        raise ValueError(f"Unknown forecast family {family}")
    next_columns = [f"next_{i}_schedule_row" for i in (1, 2, 3)]
    upcoming = routes.lazy().select("schedule_row_number", *next_columns).unpivot(
        on=next_columns, index="schedule_row_number", variable_name="_step", value_name="target_schedule_row",
    ).filter(pl.col("target_schedule_row").is_not_null()).with_columns(
        pl.col("_step").str.slice(5, 1).cast(pl.Int8).alias("station_step")).drop("_step")
    target = routes.lazy().select(
        pl.col("schedule_row_number").alias("target_schedule_row"), pl.col("station_index").alias("target_station_index"),
        pl.col("station_code").alias("target_station_code"),
        pl.col("candidate_arrival_offset_minutes").alias("target_scheduled_offset_minutes"), "scheduled_dwell_minutes",
    )
    with_query = (states.join(upcoming, left_on="matched_schedule_source_row", right_on="schedule_row_number")
                  .join(target, on="target_schedule_row")
                  .join(runs.lazy().select("run_index", "candidate_run_id", "train_number"), on="run_index")
                  .with_columns(
                      pl.lit(family).alias("family"), grid.timestamp("cutoff_minute").alias("prediction_cutoff"),
                      grid.split_name(grid.split_id("cutoff_minute")).alias("split"),
                      (pl.col("origin_minute") + pl.col("target_scheduled_offset_minutes")).alias("scheduled_target_minute"),
                      (((pl.col("cutoff_minute").cast(pl.Int64) * 2 + FAMILIES.index(family)) * runs.height
                        + pl.col("run_index")) * 3 + pl.col("station_step") - 1).alias("sample_id"),
                  ).with_columns(
                      grid.timestamp("scheduled_target_minute").alias("conditional_scheduled_target_time"),
                      (pl.col("scheduled_target_minute") - pl.col("cutoff_minute")).alias("scheduled_lead_minutes"),
                  ).rename({"source_row_number": "latest_source_row_number"}))
    return with_query.select("sample_id", "family", "split", "cutoff_minute", "prediction_cutoff", "run_index",
                             "candidate_run_id", "service_index", "train_number", "update_index",
                             "latest_source_row_number", "matched_schedule_source_row", "target_schedule_row",
                             "target_station_index", "target_station_code", "station_step", "conditional_scheduled_target_time",
                             "scheduled_lead_minutes", "scheduled_dwell_minutes").sort("sample_id")


def join_labels(queries, views, events, grid):
    eligible = views.filter("target_candidate_eligible").select(
        "candidate_run_id", pl.col("matched_schedule_source_row").alias("target_schedule_row"),
        pl.col("split").alias("target_split"), *LABEL_FIELDS,
    ).with_columns(grid.minutes("candidate_reported_actual_arrival").alias("target_actual_minute"))
    arrivals = events.lazy().select("candidate_run_id", pl.col("matched_schedule_source_row").alias("target_schedule_row"),
                                    pl.col("event_minute").alias("observed_target_minute"))
    adjusted = (queries.select("sample_id", "cutoff_minute", "split", "candidate_run_id", "target_schedule_row")
                .join(eligible, on=["candidate_run_id", "target_schedule_row"], how="left", validate="m:1", maintain_order="left")
                .join(arrivals, on=["candidate_run_id", "target_schedule_row"], how="left", validate="m:1", maintain_order="left")
                .with_columns(
                    pl.when(pl.col("observed_target_minute") < pl.col("cutoff_minute")).then(pl.lit("already_observed"))
                    .when(pl.col("source_row_number").is_null()).then(pl.lit("no_eligible_exact_visit"))
                    .when(pl.col("split") != pl.col("target_split")).then(pl.lit("different_split"))
                    .when(pl.col("target_actual_minute") <= pl.col("cutoff_minute")).then(pl.lit("target_at_or_before_issue"))
                    .otherwise(pl.lit("eligible")).alias("supervision_outcome")))
    available = pl.col("supervision_outcome") == "eligible"
    return adjusted.select("sample_id", available.alias("target_available"), "supervision_outcome",
                           *(pl.when(available).then(name).alias(name) for name in LABEL_FIELDS),
                           pl.when(available).then(pl.col("target_actual_minute") - pl.col("cutoff_minute")).alias("realized_lead_minutes")
                           ).sort("sample_id")


def forecast_summary(queries, labels):
    combined = queries.join(labels, on="sample_id", validate="1:1")
    counts = (combined.group_by("split", "station_step").agg(
        pl.len().alias("queries"), pl.col("target_available").sum().alias("supervised"),
        pl.col("source_row_number").drop_nulls().n_unique().alias("distinct_visits"),
        (pl.col("severe_delay") == 1).sum().alias("severe"),
        (pl.col("scheduled_lead_minutes") < 0).sum().alias("scheduled_overdue"),
        pl.col("realized_lead_minutes").min().alias("min_realized_lead_minutes"),
        pl.col("realized_lead_minutes").median().alias("median_realized_lead_minutes"),
        pl.col("realized_lead_minutes").quantile(.95, interpolation="linear").alias("p95_realized_lead_minutes"),
        pl.col("realized_lead_minutes").max().alias("max_realized_lead_minutes"),
    ).sort("split", "station_step").collect())
    rows = combined.select(pl.len().alias("queries"), pl.col("target_available").sum().alias("supervised"),
                           pl.col("source_row_number").drop_nulls().n_unique().alias("unique_visits")).collect().row(0, named=True)
    repeats = (combined.filter("target_available").group_by("source_row_number").len().group_by("len")
               .agg(pl.len().alias("visits")).sort("len").collect().to_dicts())
    exclusions = labels.group_by("supervision_outcome").len().sort("supervision_outcome").collect().to_dicts()
    require(sum(row["len"] for row in exclusions) == rows["queries"], "Forecast outcome accounting differs")
    return rows | {"by_split_and_step": counts.to_dicts(), "exclusive_outcomes": exclusions,
                   "queries_per_unique_visit_histogram": repeats}
