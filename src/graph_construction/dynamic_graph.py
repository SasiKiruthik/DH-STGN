"""Sparse cutoff reconstruction from run updates and static occurrence arrays."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from src.data_preparation.train_features import delay_changes

from .train_run_state import state_intervals


CONNECTED = ("station_node", "connected_to", "station_node")
OBSERVED = ("train_node", "latest_observed_at", "station_node")
SCHEDULED = ("train_node", "scheduled_to_visit", "station_node")
REVERSE_OBSERVED = ("station_node", "observed_train", "train_node")
REVERSE_SCHEDULED = ("station_node", "scheduled_train", "train_node")
INTERACTION = ("train_node", "potential_interaction", "train_node")
RELATIONS = (CONNECTED, OBSERVED, SCHEDULED, REVERSE_OBSERVED, REVERSE_SCHEDULED, INTERACTION)
ROUTE_FEATURES = (
    "route_position", "scheduled_route_stops", "scheduled_progress_ratio", "scheduled_distance_km",
    "remaining_scheduled_distance_km", "remaining_scheduled_stops", "scheduled_dwell_minutes",
    "scheduled_running_minutes", "station_occurrence",
)
RUN_HISTORY_FEATURES = ("run_delay_change_count", "run_latest_delay_change_minutes", "run_mean_delay_change_minutes")
RUN_FIXED = ("latest_arrival_delay_minutes", *ROUTE_FEATURES, *RUN_HISTORY_FEATURES)
RUN_CONTINUOUS = (*RUN_FIXED, "observation_age_minutes")
SCHEDULE_CONTINUOUS = ("conditional_arrival_offset_minutes", "scheduled_lead_minutes", "scheduled_distance_from_latest_km",
                       "scheduled_dwell_minutes", "scheduled_running_minutes")
PAIR_CONTINUOUS = ("shared_station_count", "minimum_scheduled_gap_minutes", "arrival_delay_difference_minutes",
                   "source_observation_age_minutes", "destination_observation_age_minutes")
STATION_EDGE_CONTINUOUS = ("usable_distance_km", "ntrains")


def successor_columns(routes):
    """Add valid static scheduled occurrence references by step."""
    sort = routes.sort("train_number", "route_file_order")
    fields = []
    for step in (1, 2, 3):
        next_rank = pl.col("route_position").shift(-step).over("train_number")
        mapped = pl.col("station_index").shift(-step).over("train_number").is_not_null()
        fields.append(pl.when((next_rank == pl.col("route_position") + step) & mapped)
                      .then(pl.col("schedule_row_number").shift(-step).over("train_number")).alias(f"next_{step}_schedule_row"))
    return sort.with_columns(fields).sort("schedule_row_number")


def build_updates(events, routes, runs, end, expiry):
    evidence = delay_changes(events).sort("candidate_run_id", "event_minute", "source_row_number")
    evidence = (evidence.with_columns(
        pl.col("delay_change").is_not_null().cast(pl.Int32).cum_sum().over("candidate_run_id").alias("run_delay_change_count"),
        pl.col("delay_change").forward_fill().over("candidate_run_id").alias("run_latest_delay_change_minutes"),
        pl.col("delay_change").fill_null(0).cum_sum().over("candidate_run_id").alias("_sum"),
    ).with_columns(pl.when(pl.col("run_delay_change_count") > 0)
                   .then(pl.col("_sum") / pl.col("run_delay_change_count")).alias("run_mean_delay_change_minutes")).drop("_sum"))
    states, terminal_evidence = state_intervals(evidence, routes, end)
    latest = routes.select("schedule_row_number", "station_index", "service_index", *[x for x in ROUTE_FEATURES if x != "route_position"])
    updates = (states.join(runs.select("candidate_run_id", "run_index"), on="candidate_run_id", validate="m:1")
               .join(latest, left_on="matched_schedule_source_row", right_on="schedule_row_number", validate="m:1")
               .with_columns(pl.min_horizontal("state_end", pl.col("event_minute") + expiry + 1).alias("active_until"),
                             pl.col("delay").alias("latest_arrival_delay_minutes"))
               .select("run_index", "service_index", "station_index", "source_row_number", "matched_schedule_source_row",
                       "origin_minute", "event_minute", "state_start", "active_until", *RUN_FIXED)
               .sort("state_start", "run_index").with_row_index("update_index"))
    terminals = (terminal_evidence.filter(pl.col("is_destination") & (pl.col("event_minute") == pl.col("_terminal_minute")))
                 .sort("candidate_run_id", "event_minute", "source_row_number")
                 .unique("candidate_run_id", keep="first", maintain_order=True)
                 .join(runs.select("candidate_run_id", "run_index"), on="candidate_run_id", validate="m:1")
                 .select("run_index", "source_row_number", (pl.col("event_minute") + 1).alias("deactivation_cutoff_minute"))
                 .sort("deactivation_cutoff_minute", "run_index"))
    return updates, terminals


@dataclass
class Edges:
    index: np.ndarray
    values: dict
    audit: dict


def edge_index(source, destination):
    return np.vstack((source, destination)).astype(np.int64, copy=False)


def reverse(edge):
    return Edges(edge.index[::-1], edge.values, edge.audit)


def potential_interactions(scheduled, age, delay, window=30, cap=16):
    """Index by station and search the inclusive arrival-time window."""
    a, station = scheduled.index
    minute = scheduled.audit["scheduled_arrival_minute"]
    valid = np.isfinite(minute)
    a, station, minute = a[valid], station[valid], minute[valid].astype(np.int64)
    order = np.lexsort((a, minute, station))
    a, station, minute = a[order], station[order], minute[order]
    # Event minute range is far smaller than the station stride.
    ordered_clock = station * 10_000_000 + minute
    positions = np.arange(len(order))
    right = np.searchsorted(ordered_clock, ordered_clock + window, side="right")
    sizes = right - positions - 1
    first = np.repeat(positions, sizes)
    second = first + 1 + np.arange(int(sizes.sum())) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    distinct = a[first] != a[second]
    first, second = first[distinct], second[distinct]
    left = np.minimum(a[first], a[second])
    right = np.maximum(a[first], a[second])
    shifts = minute[second] - minute[first]
    degrees = np.zeros(len(age), dtype=np.int16)
    early = minute[first] < scheduled.audit["cutoff_minute"]
    late = minute[second] < scheduled.audit["cutoff_minute"]
    left_overdue, right_overdue = np.where(a[first] == left, early, late), np.where(a[first] == left, late, early)
    if len(left):
        order = np.lexsort((station[first], right, left))
        left, right = left[order], right[order]
        station_sorted = station[first][order]
        head = np.r_[True, (left[1:] != left[:-1]) | (right[1:] != right[:-1])]
        breaks = np.flatnonzero(head)
        station_head = head | np.r_[True, station_sorted[1:] != station_sorted[:-1]]
        shared = np.add.reduceat(station_head.astype(np.int16), breaks)
        gaps = np.minimum.reduceat(shifts[order], breaks)
        left_overdue = np.logical_or.reduceat(left_overdue[order], breaks)
        right_overdue = np.logical_or.reduceat(right_overdue[order], breaks)
        left, right = left[breaks], right[breaks]
        ranks = np.lexsort((right, left, -shared, gaps))
        keep = []
        for i in ranks:
            u, v = left[i], right[i]
            if degrees[u] < cap and degrees[v] < cap:
                keep.append(i)
                degrees[u] += 1
                degrees[v] += 1
        selected = np.array(keep, dtype=np.int64)
        left, right, shared, gaps, left_overdue, right_overdue = (
            field[selected] for field in (left, right, shared, gaps, left_overdue, right_overdue))
        candidates = len(ranks)
    else:
        shared, gaps = np.empty(0, dtype=np.int16), np.empty(0, dtype=np.int64)
        candidates = 0
    u, v = np.r_[left, right], np.r_[right, left]
    edge = Edges(edge_index(u, v), {
        "shared_station_count": np.tile(shared, 2),
        "minimum_scheduled_gap_minutes": np.tile(gaps, 2),
        "arrival_delay_difference_minutes": delay[u] - delay[v],
        "source_observation_age_minutes": age[u],
        "destination_observation_age_minutes": age[v],
        "source_overdue_at_shared_station": np.r_[left_overdue, right_overdue],
        "destination_overdue_at_shared_station": np.r_[right_overdue, left_overdue],
    }, {})
    return edge, {"candidate_pairs": candidates, "retained_pairs": len(left), "degrees": degrees}


class GraphIndex:
    def __init__(self, updates, routes, station_edges, window=30, cap=16):
        self.updates = {col: updates[col].to_numpy() for col in updates.columns}
        self.routes = {col: routes[col].to_numpy() for col in (
            "station_index", "candidate_arrival_offset_minutes", "scheduled_distance_km", "scheduled_dwell_minutes",
            "scheduled_running_minutes", "next_1_schedule_row", "next_2_schedule_row", "next_3_schedule_row")}
        self.static = Edges(edge_index(station_edges["source_index"].to_numpy(), station_edges["destination_index"].to_numpy()),
                            {name: station_edges[name].to_numpy() for name in (*STATION_EDGE_CONTINUOUS, "valid_topology_distance")},
                            {"source_row_number": station_edges["source_row_number"].to_numpy(),
                             "distance_km": station_edges["distance_km"].to_numpy()})
        self.window, self.cap = window, cap

    def active_rows(self, cutoff):
        size = np.searchsorted(self.updates["state_start"], cutoff, side="right")
        local = np.flatnonzero(self.updates["active_until"][:size] > cutoff)
        return local[np.argsort(self.updates["run_index"][local], kind="stable")]

    def node_fields(self, selected, cutoff):
        fields = {col: val[selected] for col, val in self.updates.items()}
        fields["observation_age_minutes"] = cutoff - fields["event_minute"]
        return fields

    def view(self, cutoff):
        selected = self.active_rows(cutoff)
        fields = self.node_fields(selected, cutoff)
        age = fields["observation_age_minutes"]
        delay = fields["latest_arrival_delay_minutes"]
        local = np.arange(len(selected))
        latest_row = fields["matched_schedule_source_row"] - 1
        observed = Edges(edge_index(local, fields["station_index"]), {
            "latest_arrival_delay_minutes": delay, "observation_age_minutes": age,
            "route_position_valid": np.isfinite(fields["route_position"]),
        }, {"source_row_number": fields["source_row_number"]})
        candidate = np.column_stack([self.routes[f"next_{step}_schedule_row"][latest_row] for step in (1, 2, 3)])
        origin, step = np.nonzero(np.isfinite(candidate))
        scheduled_ids = candidate[origin, step].astype(np.int64)
        destination = scheduled_ids - 1
        route = self.routes
        scheduled_minute = fields["origin_minute"][origin] + route["candidate_arrival_offset_minutes"][destination]
        scheduled = Edges(edge_index(origin, route["station_index"][destination]), {
            "conditional_arrival_offset_minutes": route["candidate_arrival_offset_minutes"][destination],
            "scheduled_lead_minutes": scheduled_minute - cutoff,
            "scheduled_distance_from_latest_km": route["scheduled_distance_km"][destination] - route["scheduled_distance_km"][latest_row[origin]],
            "scheduled_dwell_minutes": route["scheduled_dwell_minutes"][destination],
            "scheduled_running_minutes": route["scheduled_running_minutes"][destination],
            "station_step": step + 1, "scheduled_overdue": scheduled_minute < cutoff,
            "scheduled_time_valid": np.isfinite(scheduled_minute),
        }, {"scheduled_visit_id": scheduled_ids, "scheduled_arrival_minute": scheduled_minute, "cutoff_minute": cutoff})
        interaction, stats = potential_interactions(scheduled, age, delay, self.window, self.cap)
        return fields, {
            CONNECTED: self.static, OBSERVED: observed, SCHEDULED: scheduled, REVERSE_OBSERVED: reverse(observed),
            REVERSE_SCHEDULED: reverse(scheduled), INTERACTION: interaction,
        }, stats
