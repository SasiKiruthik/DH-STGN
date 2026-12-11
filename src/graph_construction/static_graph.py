"""Preserve immutable rail topology and route occurrence indexes."""

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from src.data_preparation.feature_validation import require


def station_connectivity(stations, topology):
    stations = stations.sort("station_code")
    require(stations["station_index"].to_list() == list(range(stations.height)), "Unstable station index")
    require(stations["station_code"].n_unique() == stations.height, "Station identifier repeated")
    lookup = stations.select("station_code", "station_index")
    ordered = (topology.join(lookup, left_on="from_station_code", right_on="station_code", how="left", validate="m:1")
               .rename({"station_index": "source_index"})
               .join(lookup, left_on="to_station_code", right_on="station_code", how="left", validate="m:1")
               .rename({"station_index": "destination_index"}).sort("source_row_number"))
    require(not ordered["source_index"].null_count() and not ordered["destination_index"].null_count()
            and ordered["released_connectivity_eligible"].all(), "Unsupported topology endpoint")
    attrs = ordered.drop("source_index", "destination_index")
    forward = ordered.select("source_index", "destination_index").hstack(attrs)
    reverse = ordered.select(pl.col("destination_index").alias("source_index"),
                             pl.col("source_index").alias("destination_index")).hstack(attrs)
    directed = pl.concat([forward, reverse]).sort("source_index", "destination_index", "source_row_number")
    source, destination = (directed[name].to_numpy() for name in ("source_index", "destination_index"))
    require(not np.any(source == destination), "Unexpected topology self edge")
    require(directed.select("source_index", "destination_index").n_unique() == directed.height, "Duplicate directed edge")
    require(np.array_equal(np.bincount(source, minlength=stations.height), stations["station_degree"].to_numpy()),
            "Station degree differs from accepted release")
    adjacency = csr_matrix((np.ones(directed.height, dtype=np.int8), (source, destination)), shape=(stations.height,) * 2)
    _, labels = connected_components(adjacency, directed=False)
    components = (stations.with_columns(pl.Series("_component", labels)).group_by("_component")
                  .agg(pl.len().alias("size"), pl.col("released_component_id").n_unique().alias("release_groups"),
                       pl.col("released_component_size").first().alias("released_size")))
    require(components.filter((pl.col("release_groups") != 1) | (pl.col("size") != pl.col("released_size"))).is_empty(),
            "Released components differ")
    require(directed.filter((pl.col("distance_km") <= 0) & (pl.col("valid_topology_distance") |
                            pl.col("usable_distance_km").is_not_null())).is_empty(), "Nonpositive distance is numerically exposed")
    return stations, directed, sorted(components["size"].to_list(), reverse=True)


def service_index(observations, schedules, vocabulary):
    service = pl.concat([observations.select("train_number").unique(), schedules.select("train_number").unique()])
    service = service.unique().sort("train_number")
    require(not service["train_number"].null_count(), "Null released train service identifier")
    return service.with_row_index("service_index").with_columns(
        pl.col("train_number").replace_strict(vocabulary, default=0, return_dtype=pl.Int32).alias("frozen_train_category"))


def route_templates(schedules, routes, service, stations):
    context = schedules.select(
        pl.col("source_row_number").alias("schedule_row_number"), "route_file_order", "route_serial",
        "route_serial_order", "station_occurrence_in_file_order", "station_occurrence_by_route_serial",
        "route_order_conflict", "duplicate_route_serial", "constant_clock_multistop_route",
        "repeated_station_in_route", "distance_from_origin_km",
    )
    return (routes.join(context, on="schedule_row_number", validate="1:1", maintain_order="left")
            .join(service.select("service_index", "train_number"), on="train_number", validate="m:1", maintain_order="left")
            .join(stations.select("station_code", "station_index"), on="station_code", how="left", validate="m:1", maintain_order="left")
            .sort("schedule_row_number"))
