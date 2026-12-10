"""Conditional route and station context from the released timetable and topology."""

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix


ROUTE_CONTEXT = (
    "route_position", "scheduled_route_stops", "scheduled_progress_ratio", "scheduled_distance_km",
    "remaining_scheduled_distance_km", "remaining_scheduled_stops", "is_origin", "is_destination",
    "scheduled_dwell_minutes", "scheduled_running_minutes", "station_occurrence",
)


def route_features(schedule):
    data = schedule.sort("train_number", "route_file_order").with_columns(
        pl.len().over("train_number").cast(pl.Int32).alias("_stops"),
        pl.col("distance_from_origin_km").last().over("train_number").alias("_end_distance"),
        pl.col("candidate_departure_offset_minutes").shift(1).over("train_number").alias("_prior_departure"),
        (pl.col("distance_from_origin_km").diff().over("train_number") >= 0).fill_null(True).alias("_distance_step_valid"),
    ).with_columns(pl.col("_distance_step_valid").all().over("train_number").alias("_monotonic_distance"))
    valid = ~pl.col("route_order_conflict") & pl.col("valid_station_identifier") & pl.col("record_width_valid")
    distance = valid & pl.col("_monotonic_distance") & (pl.col("distance_from_origin_km") >= 0)
    return data.select(
        pl.col("source_row_number").alias("schedule_row_number"), "train_number", "station_code",
        "scheduled_arrival_clock_minute", "scheduled_departure_clock_minute",
        "candidate_arrival_offset_minutes", "candidate_departure_offset_minutes",
        valid.alias("route_position_valid"),
        pl.when(valid).then("route_file_order").alias("route_position"),
        pl.when(valid).then("_stops").alias("scheduled_route_stops"),
        pl.when(valid & (pl.col("_stops") > 1))
        .then((pl.col("route_file_order") - 1) / (pl.col("_stops") - 1)).alias("scheduled_progress_ratio"),
        pl.when(distance).then("distance_from_origin_km").alias("scheduled_distance_km"),
        pl.when(distance).then(pl.col("_end_distance") - pl.col("distance_from_origin_km")).alias("remaining_scheduled_distance_km"),
        pl.when(valid).then(pl.col("_stops") - pl.col("route_file_order")).alias("remaining_scheduled_stops"),
        pl.when(valid).then(pl.col("route_file_order") == 1).alias("is_origin"),
        pl.when(valid).then(pl.col("route_file_order") == pl.col("_stops")).alias("is_destination"),
        pl.when(valid).then(pl.col("candidate_departure_offset_minutes") - pl.col("candidate_arrival_offset_minutes"))
        .alias("scheduled_dwell_minutes"),
        pl.when(valid & (pl.col("route_file_order") > 1))
        .then(pl.col("candidate_arrival_offset_minutes") - pl.col("_prior_departure")).alias("scheduled_running_minutes"),
        pl.when(valid).then("station_occurrence_by_route_serial").alias("station_occurrence"),
    ).sort("schedule_row_number")


def spatial_features(stations, topology):
    stations = stations.sort("station_code").with_row_index("station_index")
    edges = topology.select(
        "source_row_number", "from_station_code", "to_station_code", "distance_raw", "distance_km", "ntrains_raw", "ntrains",
        "valid_topology_distance", "released_connectivity_eligible", "released_component_id",
        pl.when("valid_topology_distance").then("distance_km").alias("usable_distance_km"),
    ).sort("source_row_number")
    valid = edges.filter("released_connectivity_eligible")
    if valid.height != topology.height:
        raise ValueError("Unexpected invalid released topology endpoints")
    index = dict(stations.select("station_code", "station_index").iter_rows())
    first = np.array([index[code] for code in valid["from_station_code"]])
    second = np.array([index[code] for code in valid["to_station_code"]])
    row, col = np.r_[first, second], np.r_[second, first]
    # Temporary sparse incidence operator for completed-hour aggregation.
    adjacency = csr_matrix((np.ones(len(row), dtype=np.int8), (row, col)), shape=(len(index), len(index)))
    adjacency.data[:] = 1
    if (adjacency.nnz, edges.height) != (18672, 9336):
        raise ValueError("Released undirected connectivity is inconsistent")
    station = stations.select(
        "station_index", "station_code", "station_zone", "released_component_id", "released_component_size",
        pl.Series("station_degree", np.diff(adjacency.indptr), dtype=pl.Int32),
    )
    return station, edges, adjacency


def timetable_slots(routes):
    slots = (routes.filter(pl.col("route_position_valid") & pl.col("candidate_departure_offset_minutes").is_not_null())
             .select("station_code", "schedule_row_number", pl.col("scheduled_departure_clock_minute").alias("minute"))
             .sort("station_code", "minute", "schedule_row_number")
             .with_columns(pl.col("minute").shift(1).over("station_code").alias("_prior"),
                           pl.col("minute").last().over("station_code").alias("_last"),
                           pl.len().over("station_code").alias("_station_slots"))
             .with_columns((pl.col("minute") // 60).cast(pl.Int8).alias("hour_of_day"),
                           pl.when(pl.col("_station_slots") >= 2)
                           .then(pl.col("minute") - pl.coalesce(pl.col("_prior"), pl.col("_last") - 1440)).alias("gap")))
    return (slots.group_by("station_code", "hour_of_day")
            .agg(pl.len().cast(pl.Int32).alias("template_departure_slots"),
                 pl.col("gap").mean().alias("template_headway_minutes"))
            .sort("station_code", "hour_of_day"))
