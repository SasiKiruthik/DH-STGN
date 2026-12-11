"""Independent topology, causal state and sparse interaction replay."""

from collections import Counter, defaultdict, deque
from itertools import groupby
from operator import itemgetter

import numpy as np
import polars as pl

from .release import BOUNDS, END, TOL, check, equal_frame, json_read, minutes, partition


RELATIONS = (
    ("station_node", "connected_to", "station_node"), ("train_node", "latest_observed_at", "station_node"),
    ("train_node", "scheduled_to_visit", "station_node"), ("station_node", "observed_train", "train_node"),
    ("station_node", "scheduled_train", "train_node"), ("train_node", "potential_interaction", "train_node"),
)
RUN_STATE_FIELDS = ("latest_arrival_delay_minutes", "route_position", "scheduled_route_stops", "scheduled_progress_ratio",
                    "scheduled_distance_km", "remaining_scheduled_distance_km", "remaining_scheduled_stops",
                    "scheduled_dwell_minutes", "scheduled_running_minutes", "station_occurrence",
                    "run_delay_change_count", "run_latest_delay_change_minutes", "run_mean_delay_change_minutes")
SCHEDULE_FIELDS = ("conditional_arrival_offset_minutes", "scheduled_lead_minutes", "scheduled_distance_from_latest_km",
                   "scheduled_dwell_minutes", "scheduled_running_minutes")
INTERACTION_FIELDS = ("shared_station_count", "minimum_scheduled_gap_minutes", "arrival_delay_difference_minutes",
                      "source_observation_age_minutes", "destination_observation_age_minutes")


def static_graph(release, obs, schedules, stations, topology):
    g_station = release.read("task4", "static/station_nodes.parquet")
    g_service = release.read("task4", "static/train_service_index.parquet")
    g_run = release.read("task4", "static/train_run_index.parquet")
    g_edges = release.read("task4", "static/station_edges.parquet")
    g_routes = release.read("task4", "static/train_route_templates.parquet")
    index = dict(g_station.select("station_code", "station_index").iter_rows())
    check(list(index) == sorted(stations["station_code"]) and list(index.values()) == list(range(4735)), "Station registry changed")
    equal_frame(g_station.select("station_code", "station_zone", "released_component_id"),
                stations.select("station_code", "station_zone", "released_component_id").sort("station_code"), "Station graph metadata")
    expected = set()
    neighbours = defaultdict(set)
    for row, first, second, distance, passages in topology.select(
        "source_row_number", "from_station_code", "to_station_code", "distance_km", "ntrains").iter_rows():
        a, b = index[first], index[second]
        check(a != b, "Released station self edge")
        neighbours[a].add(b)
        neighbours[b].add(a)
        good = distance > 0
        vals = (row, distance, passages, good, distance if good else None)
        expected.update([(a, b, *vals), (b, a, *vals)])
    cols = ["source_index", "destination_index", "source_row_number", "distance_km", "ntrains", "valid_topology_distance", "usable_distance_km"]
    check(g_edges.height == 18672 and set(g_edges.select(cols).iter_rows()) == expected, "Directed station edges differ from exact source reversals")
    check(g_station["station_degree"].to_list() == [len(neighbours[i]) for i in range(4735)], "Station degree differs")
    unvisited, sizes = set(range(4735)), []
    while unvisited:
        queue = deque([unvisited.pop()])
        size = 0
        while queue:
            node = queue.popleft()
            size += 1
            new = neighbours[node] & unvisited
            unvisited -= new
            queue.extend(new)
        sizes.append(size)
    check(sorted(sizes) == [2, 6, 4727], "Released components differ")
    services = sorted(obs["train_number"].unique())
    check(g_service["train_number"].to_list() == services and g_service["service_index"].to_list() == list(range(3892)),
          "Service identities/indices differ")
    frozen = release.manifests["task3"]["tables"]["train_features"]["feature_allowlist"]
    check("train_number" in frozen["categorical"], "Service vocabulary is missing")
    vocab = json_read(release.folders["task3"] / "normalization_parameters.json")["tables"]["train_features"]["categories"]["train_number"]
    check(g_service["frozen_train_category"].to_list() == [vocab.get(code, 0) for code in services], "Frozen global service vocabulary differs")
    runs = (obs.select("train_number", "date_key_raw").unique()
            .with_columns(pl.concat_str("train_number", "date_key_raw", separator="/").alias("candidate_run_id"))
            .sort("candidate_run_id").with_row_index("run_index")
            .join(g_service.select("train_number", "service_index"), on="train_number", maintain_order="left", validate="m:1"))
    equal_frame(g_run.select(runs.columns), runs, "Candidate run registry")
    check(runs.height == 57485, "Candidate run count differs")
    check(g_routes.height == 85055 and g_routes["schedule_row_number"].to_list() == list(range(1, 85056)), "Route lineage index invalid")
    fields = ["train_number", "station_code", "route_file_order", "route_order_conflict", "candidate_arrival_offset_minutes",
              "candidate_departure_offset_minutes", "distance_from_origin_km", "station_occurrence_by_route_serial"]
    equal_frame(g_routes.select(fields), schedules.select(fields), "Static route template source")

    supported = g_routes.filter("route_position_valid")
    check(supported["route_position"].equals(supported["route_file_order"]), "Supported static route ranks differ")
    numeric = supported.with_columns(
        (pl.col("candidate_departure_offset_minutes") - pl.col("candidate_arrival_offset_minutes")).alias("_dwell"),
    ).sort("train_number", "route_position").with_columns(
        (pl.col("candidate_arrival_offset_minutes") - pl.col("candidate_departure_offset_minutes").shift().over("train_number")).alias("_running"),
        pl.when(pl.col("scheduled_route_stops") > 1)
        .then((pl.col("route_position") - 1) / (pl.col("scheduled_route_stops") - 1)).alias("_progress"),
    )
    for actual, comparison in (("scheduled_dwell_minutes", "_dwell"), ("scheduled_running_minutes", "_running"),
                               ("scheduled_progress_ratio", "_progress")):
        check(numeric[actual].eq_missing(numeric[comparison]).all(), f"{actual} arithmetic differs")
    check(supported.filter(pl.col("scheduled_distance_km").is_not_null() & ((pl.col("scheduled_distance_km") < 0)
                          | (pl.col("scheduled_distance_km") != pl.col("distance_from_origin_km")))).is_empty(), "Invalid route distance exposed")

    by_position = {(row["train_number"], row["route_position"]): row for row in supported.iter_rows(named=True)}
    next_rows = []
    for row in supported.iter_rows(named=True):
        for h in (1, 2, 3):
            future = by_position.get((row["train_number"], row["route_position"] + h))
            good = future is not None and future["station_index"] is not None
            expected_id = future["schedule_row_number"] if good else None
            check(row[f"next_{h}_schedule_row"] == expected_id, f"Route step {h} skips or substitutes an occurrence")
            if good:
                next_rows.append((row["schedule_row_number"], h, expected_id, future["station_code"], future["station_index"],
                                  future["candidate_arrival_offset_minutes"], future["scheduled_dwell_minutes"], row["train_number"]))
    cols = ["matched_schedule_source_row", "station_step", "next_row", "next_station", "next_station_index",
            "next_offset", "next_dwell", "next_train"]
    successors = pl.DataFrame(next_rows, schema=cols, orient="row").cast({"station_step": pl.Int8})
    return ({"stations": len(index), "edges": len(expected), "components": sorted(sizes, reverse=True),
             "routes": g_routes.height, "services": len(services), "candidate_runs": runs.height},
            g_routes, g_station, g_edges, g_service, runs, successors, neighbours)


def replay_states(events, runs, station_ids, offsets, end=END, cap=360):
    """Plain chronological replay. First terminal minute closes the run after that minute."""
    ids = dict(runs.select("candidate_run_id", "run_index").iter_rows())
    states, terminal_rows = [], []
    ordered = events.select("candidate_run_id", "event_minute", "source_row_number", "schedule_row", "position",
                             "station_code", "delay", "terminal").sort("candidate_run_id", "event_minute", "source_row_number")
    for run, records in groupby(ordered.iter_rows(), itemgetter(0)):
        previous_state = None
        seen = {}
        count = 0
        total, last = 0, None
        for minute, group in groupby(records, itemgetter(1)):
            batch = list(group)
            if previous_state is not None:
                expiry = min(minute + 1, previous_state[1] + cap + 1, end)
                states.append((*previous_state, expiry))
            if minute + 1 >= end or any(record[7] for record in batch):
                first_terminal = next((record[2] for record in batch if record[7]), None)
                if first_terminal is not None:
                    terminal_rows.append((ids[run], first_terminal, minute + 1))
                previous_state = None
                break
            for _, _, src, schedule, position, station, delay, _ in batch:
                previous = seen.get(position - 1)
                if previous is not None and previous[0] < minute:
                    last = delay - previous[1]
                    total += last
                    count += 1
                seen[position] = minute, delay
            previous_state = (ids[run], minute, src, schedule, position, station_ids[station], delay, minute + 1,
                              minute - delay - offsets[schedule], count, last, (total / count) if count else None)
        if previous_state is not None:
            states.append((*previous_state, min(previous_state[1] + cap + 1, end)))
    cols = ["run_index", "event_minute", "source_row_number", "matched_schedule_source_row", "route_position", "station_index",
            "latest_arrival_delay_minutes", "state_start", "origin_minute", "run_delay_change_count",
            "run_latest_delay_change_minutes", "run_mean_delay_change_minutes", "active_until"]
    state = pl.DataFrame(states, schema=cols, orient="row", infer_schema_length=None).sort("state_start", "run_index")
    terminal = pl.DataFrame(terminal_rows, schema=["run_index", "source_row_number", "deactivation_cutoff_minute"], orient="row")
    return state, terminal.sort("deactivation_cutoff_minute", "run_index")


def interactions(visits):
    """Enumerate qualifying pairs within each station window and rank undirected pairs."""
    buckets = defaultdict(list)
    for run, station, minute in visits:
        if minute is not None:
            buckets[station].append((minute, run))
    shared = {}
    for station, rows in buckets.items():
        rows.sort()
        for i, (time, run) in enumerate(rows):
            for later, other in rows[i+1:]:
                if later > time + 30:
                    break
                if run == other:
                    continue
                key = (min(run, other), max(run, other))
                best, stations = shared.get(key, (31, set()))
                stations.add(station)
                shared[key] = (min(best, later - time), stations)
    degree = Counter()
    picked = {}
    for (a, b), (gap, common) in sorted(shared.items(), key=lambda item: (item[1][0], -len(item[1][1]), *item[0])):
        if degree[a] < 16 and degree[b] < 16:
            picked[a, b] = (gap, len(common))
            degree[a] += 1
            degree[b] += 1
    return len(shared), picked, degree


class MomentsCheck:
    """Verify frozen numerical counts and moments using independent aggregate arithmetic."""
    def __init__(self):
        self.rows = Counter()
        self.total = Counter()
        self.squares = Counter()

    def add(self, name, values):
        numbers = np.asarray(values, dtype=np.float64)
        check(not np.isinf(numbers).any(), f"Infinite feature {name}")
        valid = numbers[np.isfinite(numbers)]
        self.rows[name] += len(valid)
        self.total[name] += float(np.sum(valid))
        self.squares[name] += float(np.dot(valid, valid))

    def verify(self, params, scope):
        check(set(self.rows) == set(params), f"{scope} normalization fields differ")
        for name in params:
            p = params[name]
            n = self.rows[name]
            mean = self.total[name] / n if n else 0
            std = np.sqrt(max(self.squares[name] / n - mean**2, 0)) if n else 0
            scale = 1. if n == 0 or p["zero_variance"] else std
            check(p["training_nonnull_count"] == n and np.isclose(p["mean"], mean, rtol=1e-10, atol=TOL)
                  and np.isclose(p["scale"], scale, rtol=1e-7, atol=1e-7)
                  and (not p["zero_variance"] or std < 1e-5), f"{scope}.{name} frozen statistics disagree with training population")


def audit_graph(release, events, routes, stations, edges, runs):
    index = dict(stations.select("station_code", "station_index").iter_rows())
    offsets = dict(routes.select("schedule_row_number", "candidate_arrival_offset_minutes").iter_rows())
    expected, terminal = replay_states(events, runs, index, offsets)
    updates = release.read("task4", "dynamic/train_node_updates.parquet")
    equal_frame(updates.select(expected.columns), expected, "All causal run updates and propagation")
    service_indices = np.array(runs["service_index"].to_list())
    check(np.array_equal(service_indices[updates["run_index"].to_numpy()], updates["service_index"].to_numpy()),
          "Run state references a different service")
    equal_frame(release.read("task4", "dynamic/terminal_updates.parquet"), terminal, "First terminal evidence")
    del expected, terminal
    template = routes.select("schedule_row_number", "scheduled_route_stops", "scheduled_progress_ratio", "scheduled_distance_km",
                             "remaining_scheduled_distance_km", "remaining_scheduled_stops", "scheduled_dwell_minutes",
                             "scheduled_running_minutes", "station_occurrence")
    route_state = updates.select("matched_schedule_source_row", *template.columns[1:]).join(
        template.rename({"schedule_row_number": "matched_schedule_source_row"}), on="matched_schedule_source_row", suffix="_template",
        validate="m:1")
    check(all(route_state[name].eq_missing(route_state[name+"_template"]).all() for name in template.columns[1:]), "Run route context differs from its own static visit")
    del route_state
    evidence = events.with_columns((pl.col("event_minute") + 1).alias("cutoff_minute")).filter(pl.col("cutoff_minute") < END)
    at = (evidence.group_by("cutoff_minute").agg(pl.len().alias("available_arrivals"),
                                              pl.col("candidate_run_id").n_unique().alias("affected_runs")).sort("cutoff_minute"))
    begin, end = updates["state_start"].to_numpy(), updates["active_until"].to_numpy()
    diff = np.zeros(END + 1, dtype=np.int64)
    np.add.at(diff, begin, 1)
    np.add.at(diff, end, -1)
    active = np.cumsum(diff[:-1])
    event_index = release.read("task4", "dynamic/event_cutoff_index.parquet")
    expected = at.with_columns(pl.Series("active_train_nodes", active[at["cutoff_minute"].to_numpy()]),
                               partition("cutoff_minute").alias("split"))
    equal_frame(event_index.select(expected.columns), expected, "Full event index")
    check(event_index.height == 43089 and event_index["cutoff_minute"].equals(event_index.select(minutes("prediction_cutoff")).to_series()),
          "Event cutoff time and key differ")
    rows = release.read("task4", "graph_snapshot_index.parquet")
    summary = []
    route_by_row = {row["schedule_row_number"]: row for row in routes.iter_rows(named=True)}
    update_cols = ["run_index", "matched_schedule_source_row", "origin_minute", "event_minute", "latest_arrival_delay_minutes"]
    arrays = {c: updates[c].to_numpy() for c in update_cols}
    norm = {
        "train_node": MomentsCheck(), "connected_to": MomentsCheck(), "latest_observed_at": MomentsCheck(),
        "scheduled_to_visit": MomentsCheck(), "potential_interaction": MomentsCheck(),
    }
    original = edges.unique("source_row_number")
    for name in ("usable_distance_km", "ntrains"):
        norm["connected_to"].add(name, original[name].to_numpy())
    train_left, train_right = BOUNDS["train"]
    fixed = updates.filter((pl.col("state_start") < train_right) & (pl.col("active_until") > train_left))
    for name in RUN_STATE_FIELDS:
        norm["train_node"].add(name, fixed[name].to_numpy())
    del fixed
    for cutoff in range(0, END, 60):
        selected = np.flatnonzero((begin <= cutoff) & (cutoff < end))
        selected = selected[np.argsort(arrays["run_index"][selected])]
        fields = {name: array[selected] for name, array in arrays.items()}
        n = len(selected)
        check(n == active[cutoff] and len(set(fields["run_index"])) == n, "Independent snapshot has duplicate active run state")
        age = cutoff - fields["event_minute"]
        check(np.all((age > 0) & (age <= 360)), "Independent snapshot violates approved six-hour threshold")
        visits, attributes = [], []
        for local, (row_id, origin_minute) in enumerate(zip(fields["matched_schedule_source_row"], fields["origin_minute"], strict=True)):
            current = route_by_row[row_id]
            for h in (1, 2, 3):
                candidate = current[f"next_{h}_schedule_row"]
                if candidate is None:
                    continue
                dest = route_by_row[candidate]
                offset, dest_distance, distance = (dest["candidate_arrival_offset_minutes"], dest["scheduled_distance_km"], current["scheduled_distance_km"])
                clock = int(origin_minute + offset) if offset is not None else None
                visits.append((local, dest["station_index"], clock))
                attributes.append((offset, clock-cutoff if clock is not None else None,
                                   dest_distance-distance if dest_distance is not None and distance is not None else None,
                                   dest["scheduled_dwell_minutes"], dest["scheduled_running_minutes"]))
        candidates, pairs, degree = interactions(visits)
        summary.append((cutoff, active[cutoff], 4735, candidates, len(pairs), candidates-len(pairs), n-len(degree),
                        18672, n, len(visits), n, len(visits), 2*len(pairs), 18672+2*n+2*len(visits)+2*len(pairs)))
        if train_left <= cutoff < train_right:
            norm["train_node"].add("observation_age_minutes", age)
            norm["latest_observed_at"].add("observation_age_minutes", age)
            norm["latest_observed_at"].add("latest_arrival_delay_minutes", fields["latest_arrival_delay_minutes"])
            for j, name in enumerate(SCHEDULE_FIELDS):
                norm["scheduled_to_visit"].add(name, [value[j] for value in attributes])
            pair_rows = []
            for (u, v), (gap, count) in pairs.items():
                for i, j in [(u, v), (v, u)]:
                    pair_rows.append((count, gap, fields["latest_arrival_delay_minutes"][i] - fields["latest_arrival_delay_minutes"][j],
                                      age[i], age[j]))
            for j, name in enumerate(INTERACTION_FIELDS):
                norm["potential_interaction"].add(name, [values[j] for values in pair_rows])
    cols = ["cutoff_minute", "active_train_nodes", "station_nodes", "interaction_candidates", "interaction_pairs_retained",
            "interaction_pairs_dropped", "isolated_interaction_train_nodes", *[f"edge_count_{r[1]}" for r in RELATIONS], "total_directed_edges"]
    independent = pl.DataFrame(summary, schema=cols, orient="row")
    equal_frame(rows.select(cols), independent, "All 720 independent hourly graph counts")
    check(rows.select(partition("cutoff_minute")).to_series().equals(rows["split"]), "Hourly split assignment differs")
    check(rows.height == 720 and rows["total_directed_edges"].max() == 33716, "Hourly inventory differs")
    return ({"hourly_cutoffs": rows.height, "event_cutoffs": event_index.height, "causal_state_updates": updates.height,
             "hourly_maximum_edges": rows["total_directed_edges"].max(),
             "hourly_maximum_active_runs": rows["active_train_nodes"].max(),
             "event_maximum_active_runs": event_index["active_train_nodes"].max()}, updates, rows, event_index, norm)
