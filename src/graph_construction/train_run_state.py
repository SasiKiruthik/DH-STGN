"""Causal state intervals for testing roster policies without graph materialization."""

import polars as pl


def state_intervals(events, routes, end):
    """A state's encoding ends at the next update, terminal evidence or replay boundary."""
    terminal = routes.select(
        "schedule_row_number", "is_destination",
        pl.col("candidate_arrival_offset_minutes").alias("latest_scheduled_arrival_offset"),
    )
    enriched = (events.filter(pl.col("event_minute") < end)
                .join(terminal, left_on="matched_schedule_source_row", right_on="schedule_row_number", validate="m:1")
                .with_columns(pl.col("event_minute").filter(pl.col("is_destination")).min()
                              .over("candidate_run_id").alias("_terminal_minute")))
    states = (enriched.filter(pl.col("_terminal_minute").is_null() | (pl.col("event_minute") < pl.col("_terminal_minute")))
              .sort("candidate_run_id", "event_minute", "source_row_number")
              .unique(["candidate_run_id", "event_minute"], keep="last", maintain_order=True)
              .with_columns((pl.col("event_minute") + 1).alias("state_start"),
                            (pl.col("event_minute").shift(-1).over("candidate_run_id") + 1).alias("_next_state_start"),
                            (pl.col("event_minute") - pl.col("latest_scheduled_arrival_offset") - pl.col("delay")).alias("origin_minute"))
              .with_columns(pl.min_horizontal(pl.col("_next_state_start"), pl.col("_terminal_minute") + 1, pl.lit(end))
                            .alias("state_end"))
              .filter(pl.col("state_start") < pl.col("state_end"))
              .drop("is_destination", "latest_scheduled_arrival_offset", "_next_state_start", "_terminal_minute")
              .with_row_index("state_id"))
    return states, enriched


def schedule_lookups(states, routes, horizons):
    """Create occurrence-specific queries before reading any labels."""
    projected = states.select("state_id", "candidate_run_id", "train_number", "route_position", "origin_minute", "event_minute",
                              "state_start", "state_end")
    offsets = pl.DataFrame({"station_step": pl.Series(horizons, dtype=pl.Int32)})
    visit = routes.filter("route_position_valid").select(
        "train_number", pl.col("route_position").alias("target_route_position"),
        pl.col("schedule_row_number").alias("target_schedule_row"),
        pl.col("station_code").alias("target_station_code"),
        pl.col("candidate_arrival_offset_minutes").alias("target_scheduled_offset"),
    )
    return (projected.join(offsets, how="cross")
            .with_columns((pl.col("route_position") + pl.col("station_step")).alias("target_route_position"))
            .join(visit, on=["train_number", "target_route_position"], how="inner", validate="m:1")
            .with_columns((pl.col("origin_minute") + pl.col("target_scheduled_offset")).alias("target_scheduled_minute"))
            .sort("state_id", "station_step"))
