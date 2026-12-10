"""Investigate RSTGCN in place and write aggregate audit evidence only."""

import argparse
import hashlib
import io
import json
import re
import zipfile
from array import array
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from functools import lru_cache
from itertools import groupby, pairwise
from pathlib import Path, PurePosixPath
from urllib.error import URLError
from urllib.request import Request, urlopen
from xml.etree import ElementTree

import networkx as nx
import numpy as np

try:
    from . import audit_dataset as base
except ImportError:  # Direct execution from the repository root.
    import audit_dataset as base


DAY = base.DAY
WINDOWS = (15, 30, 60, 120, 180)
REPO = "KoyenaChowdhury/RSTGCN"
OFFICIAL_SHA = "160da04cd3b5dd72588b6cc72b08e84e0b7210b4"
ARCHIVE = "Indian-Railway-Network-and-Delays.zip"
NESTED = "train_delays_Sep2024.json"


def unwrap_clock(clock, previous=None):
    """Place a scheduled clock at the first candidate minute >= previous."""
    if previous is None:
        return clock
    candidate = previous - previous % DAY + clock
    return candidate + DAY if candidate < previous else candidate


def clock_residual(scheduled, actual, delay):
    return (actual - scheduled - delay) % DAY


@lru_cache(maxsize=4096)
def decimal_delay(text):
    value = Decimal(text)
    if not value.is_finite() or value != value.to_integral_value():
        raise ValueError(f"Expected integral delay minutes, got {text!r}")
    return int(value)


def select_visit(candidates, arrival, departure):
    if not candidates:
        return None, "station_absent_from_train"
    matching = [visit for visit in candidates if (visit.arrival, visit.departure) == (arrival, departure)]
    if len(matching) == 1:
        return matching[0], "matched"
    return None, "ambiguous_visit" if matching else "clock_mismatch"


@dataclass(slots=True)
class Event:
    raw: tuple
    visit: base.Stop | None
    order_visit: base.Stop | None
    alignment: str
    dated_arrival: int
    dated_departure: int
    arrival_delay: int
    departure_delay: int
    arrival_residual: int
    departure_residual: int


def inspect_event(row, candidates=(), previous_dated_departure=None):
    _, _, _, sch_arr, act_arr, arr_delay, sch_dep, act_dep, dep_delay = row
    sch_a, act_a, sch_d, act_d = map(base.clock_minutes, (sch_arr, act_arr, sch_dep, act_dep))
    if None in (sch_a, act_a, sch_d, act_d):
        raise ValueError(f"Invalid observation clock in {row[:3]}")
    visit, alignment = select_visit(candidates, sch_a, sch_d)
    order_visit = candidates[0] if len(candidates) == 1 else visit
    dated_arrival = unwrap_clock(sch_a, previous_dated_departure)
    dated_departure = unwrap_clock(sch_d, dated_arrival)
    a_delay, d_delay = decimal_delay(arr_delay), decimal_delay(dep_delay)
    return Event(row, visit, order_visit, alignment, dated_arrival, dated_departure, a_delay, d_delay,
                 clock_residual(sch_a, act_a, a_delay), clock_residual(sch_d, act_d, d_delay))


def departure_equal(event):
    return event.arrival_delay == event.departure_delay


def assess_pair(previous, current):
    """Compare adjacent CSV records. Return gaps in minutes, including negatives."""
    if previous.departure_residual or current.arrival_residual:
        dated_gap = None
    else:
        dated_gap = (current.dated_arrival + current.arrival_delay
                     - previous.dated_departure - previous.departure_delay)
    for reason in ("station_absent_from_train", "ambiguous_visit", "clock_mismatch"):
        if reason in (previous.alignment, current.alignment):
            return None, dated_gap, reason
    if dated_gap is None:
        return None, None, "clock_delay_disagreement"
    static_gap = (current.visit.arrival_offset + current.arrival_delay
                  - previous.visit.departure_offset - previous.departure_delay)
    return static_gap, dated_gap, None


def inversion_pattern(previous, current, dated_gap):
    if current.visit.serial <= previous.visit.serial:
        return "nonincreasing_static_serial"
    if dated_gap >= 0:
        return "sign_sensitive_to_schedule_basis"
    scheduled_gap = current.visit.arrival_offset - previous.visit.departure_offset
    if scheduled_gap == 0:
        return "zero_scheduled_travel_minutes"
    if current.arrival_delay == 0:
        return "positive_delay_to_recorded_zero"
    return "positive_delays_with_drop_exceeding_scheduled_gap"


def order_pattern(previous, current):
    if previous.order_visit is None or current.order_visit is None:
        return "unresolved"
    difference = current.order_visit.serial - previous.order_visit.serial
    if difference == 1:
        return "adjacent_increasing"
    if difference > 1:
        return "increasing_with_serial_gap"
    return "same_serial" if difference == 0 else "decreasing_serial"


def observe_pair(previous, current, counts, exclusions, orders, inversions, examples):
    counts["total"] += 1
    orders[order_pattern(previous, current)] += 1
    static_gap, dated_gap, exclusion = assess_pair(previous, current)
    if dated_gap is None:
        counts["dated_excluded_clock_delay_disagreement"] += 1
    else:
        counts["dated_testable"] += 1
        counts["dated_inversions"] += dated_gap < 0
        counts["dated_zero_candidate_travel"] += dated_gap == 0
    if exclusion:
        exclusions[exclusion] += 1
        return False, dated_gap is not None and dated_gap < 0

    counts["static_testable"] += 1
    counts["static_zero_candidate_travel"] += static_gap == 0
    counts["static_positive_candidate_travel"] += static_gap > 0
    counts["shared_pairs_with_different_gap"] += static_gap != dated_gap
    counts["shared_pairs_with_dated_only_inversion"] += static_gap >= 0 > dated_gap
    counts["shared_pairs_with_static_only_inversion"] += dated_gap >= 0 > static_gap
    counts["shared_pairs_with_both_inverted"] += static_gap < 0 and dated_gap < 0
    if current.visit.serial == previous.visit.serial + 1:
        distance = current.visit.distance - previous.visit.distance
        if distance > 0:
            counts["adjacent_positive_km_candidates"] += 1
            counts["adjacent_positive_km_inversions"] += static_gap < 0
            counts["adjacent_positive_km_zero_minutes"] += static_gap == 0
            counts["adjacent_implied_speed_over_200_kmh"] += static_gap > 0 and distance * 60 > 200 * static_gap
    if static_gap < 0:
        label = inversion_pattern(previous, current, dated_gap)
        counts["static_inversions"] += 1
        counts["static_inversions_involving_ge_24h_delay"] += max(previous.departure_delay, current.arrival_delay) >= DAY
        inversions[label] += 1
        base.example(examples, label, {
            "previous": previous.raw, "current": current.raw,
            "serials": [previous.visit.serial, current.visit.serial],
            "static_scheduled_gap": current.visit.arrival_offset - previous.visit.departure_offset,
            "static_candidate_gap": static_gap, "dated_candidate_gap": dated_gap,
        })
    return static_gap < 0, dated_gap < 0


class StationArrivals:
    """Keep a compact common cohort for paired time-basis sensitivity analysis."""

    def __init__(self):
        self.stations = {}
        self.station_indices = array("i")
        self.scheduled = array("q")
        self.actual = array("q")
        self.dated_scheduled = array("q")
        self.delays = array("i")

    def add(self, station, date_minutes, event):
        station_index = self.stations.setdefault(station, len(self.stations))
        scheduled = date_minutes + event.visit.arrival_offset
        self.station_indices.append(station_index)
        self.scheduled.append(scheduled)
        self.actual.append(scheduled + event.arrival_delay)
        self.dated_scheduled.append(date_minutes + event.dated_arrival)
        self.delays.append(event.arrival_delay)

    def summary(self):
        stations = np.asarray(self.station_indices, dtype=np.int64)
        scheduled, actual, dated, delays = map(np.asarray, (self.scheduled, self.actual, self.dated_scheduled, self.delays))
        result = {}
        for width in WINDOWS:
            scheduled_keys = schedule_keys(scheduled, stations, len(self.stations), width)
            actual_keys = schedule_keys(actual, stations, len(self.stations), width)
            scheduled_stats, scheduled_unique, scheduled_means = bucket_summary(scheduled_keys, delays, len(self.stations))
            actual_stats, actual_unique, actual_means = bucket_summary(actual_keys, delays, len(self.stations))
            shared, left, right = np.intersect1d(scheduled_unique, actual_unique, assume_unique=True, return_indices=True)
            differences = actual_means[right] - scheduled_means[left]
            result[width] = {
                "scheduled_time": scheduled_stats, "candidate_actual_time": actual_stats,
                "event_bucket_changes_scheduled_to_actual": int(np.count_nonzero(scheduled_keys != actual_keys)),
                "event_bucket_changes_static_to_dated_schedule": int(np.count_nonzero(scheduled // width != dated // width)),
                "shared_nonempty_keys": int(shared.size),
                "scheduled_only_keys": int(scheduled_unique.size - shared.size),
                "actual_only_keys": int(actual_unique.size - shared.size),
                "shared_bucket_mean_absolute_difference_minutes": float(np.abs(differences).mean()) if shared.size else None,
            }
        return {"cohort_rows": int(delays.size), "station_coverage": len(self.stations), "widths_minutes": result}


def schedule_keys(minutes, stations, station_count, width):
    return minutes // width * station_count + stations


def bucket_summary(keys, delays, station_count):
    order = np.argsort(keys, kind="stable")
    unique, starts, counts = np.unique(keys[order], return_index=True, return_counts=True)
    means = np.add.reduceat(delays[order], starts, dtype=np.int64) / counts
    quantiles = np.quantile(means, [0, .10, .25, .50, .75, .90, .95, .99, 1])
    one = int(np.count_nonzero(counts == 1))
    return {
        "nonempty_windows": int(unique.size), "single_arrival_windows": one,
        "multi_arrival_windows": int(unique.size - one),
        "mean_arrival_count": float(counts.mean()), "median_arrival_count": float(np.median(counts)),
        "max_arrival_count": int(counts.max()), "stations": int(np.unique(unique % station_count).size),
        "window_mean_delay_minutes": {
            **dict(zip(("min", "p10", "p25", "median", "p75", "p90", "p95", "p99", "max"), quantiles.tolist())),
            "mean": float(means.mean()), "population_sd": float(means.std()), "unit": "minutes",
            "zero_mean_windows": int(np.count_nonzero(means == 0)),
        },
    }, unique, means


def scan_observations(path, routes, visit_index, zones):
    event_counts, run_counts, pair_counts = Counter(), Counter(), Counter()
    alignment, exclusions, orders, inversions = Counter(), Counter(), Counter(), Counter()
    examples, outside_map = defaultdict(list), defaultdict(Counter)
    route_alignment_issues, route_alignment_dates = Counter(), defaultdict(set)
    date_rows, static_date_offsets, dated_date_offsets = Counter(), Counter(), Counter()
    arrivals = StationArrivals()
    with base.csv_rows(path, base.OBSERVATIONS) as reader:
        groups = groupby(map(tuple, reader), key=lambda row: row[:2])
        seen = set()
        for (train, day), rows in groups:
            if (train, day) in seen:
                raise ValueError(f"Noncontiguous train/date group {(train, day)}")
            seen.add((train, day))
            date_minutes = date.fromisoformat(day).toordinal() * DAY
            previous = None
            first = True
            static_inversion, dated_inversion = False, False
            for row in rows:
                station = row[2]
                event = inspect_event(row, visit_index.get((train, station), ()),
                                      previous.dated_departure if previous else None)
                date_rows[day] += 1
                event_counts["rows"] += 1
                event_counts["numeric_delay_fields_equal"] += departure_equal(event)
                event_counts["raw_delay_fields_equal"] += row[5] == row[8]
                arrival_shift = event.arrival_residual + event.arrival_delay
                departure_shift = event.departure_residual + event.departure_delay
                event_counts["dwell_modulo_day_equal"] += (arrival_shift - departure_shift) % DAY == 0
                event_counts["arrival_clock_agrees"] += event.arrival_residual == 0
                event_counts["departure_clock_agrees"] += event.departure_residual == 0
                event_counts["zero_delay_arrival_clock_one_minute_later"] += event.arrival_delay == 0 and event.arrival_residual == 1
                event_counts["arrival_delay_ge_24h"] += event.arrival_delay >= DAY
                event_counts["arrival_delay_ge_24h_clock_agrees"] += event.arrival_delay >= DAY and event.arrival_residual == 0
                dated_date_offsets[event.dated_arrival // DAY] += 1
                alignment[event.alignment] += 1
                if event.visit is not None:
                    static_date_offsets[event.visit.arrival_offset // DAY] += 1
                    event_counts["aligned_rows_different_schedule_minutes"] += event.visit.arrival_offset != event.dated_arrival
                    if event.arrival_residual == 0:
                        arrivals.add(station, date_minutes, event)
                else:
                    route_alignment_issues[train, event.alignment] += 1
                    route_alignment_dates[train, event.alignment].add(day)
                if first:
                    origin = routes[train][0]
                    run_counts["first_row_matches_route_origin_station"] += station == origin.station
                    run_counts["first_row_matches_route_origin_visit"] += event.visit is origin
                    first = False
                if station not in zones:
                    outside_map[station][train] += 1
                    example = {"train": train, "date": day, "station": station, "scheduled_clocks": [row[3], row[6]],
                               "previous": previous.raw[2] if previous else None}
                    base.example(examples, "station_outside_map", example)
                if previous is not None:
                    if previous.raw[2] not in zones:
                        outside_map[previous.raw[2]][f"next:{station}"] += 1
                        before = examples["station_outside_map"]
                        if before and before[-1]["date"] == day and before[-1]["train"] == train:
                            before[-1]["next"] = station
                    if station not in zones:
                        outside_map[station][f"previous:{previous.raw[2]}"] += 1
                    s_bad, d_bad = observe_pair(previous, event, pair_counts, exclusions, orders, inversions, examples)
                    static_inversion |= s_bad
                    dated_inversion |= d_bad
                previous = event
            run_counts["groups"] += 1
            run_counts["groups_with_static_inversion"] += static_inversion
            run_counts["groups_with_dated_inversion"] += dated_inversion
            run_counts["groups_with_dated_schedule_rollover"] += previous.dated_departure >= DAY

    return {
        "events": dict(event_counts), "groups": dict(run_counts), "dates": dict(sorted(date_rows.items())),
        "route_alignment": dict(alignment),
        "route_alignment_top_train_reasons": [
            {"train": train, "reason": reason, "rows": amount, "date_keys": sorted(route_alignment_dates[train, reason])}
            for (train, reason), amount in route_alignment_issues.most_common(12)
        ],
        "static_candidate_scheduled_day_offsets": dict(static_date_offsets),
        "dated_candidate_scheduled_day_offsets": dict(dated_date_offsets),
        "consecutive_pairs": dict(pair_counts), "static_pair_exclusions": dict(exclusions),
        "file_order_vs_route_serial": dict(orders), "static_inversion_patterns": dict(inversions),
        "unmapped_station_counts": dict(outside_map), "examples": dict(examples),
    }, arrivals.summary()


def serial_collisions(stops):
    positions = defaultdict(list)
    for stop in stops:
        positions[stop.serial].append(stop.station)
    return {serial: stations for serial, stations in positions.items() if len(stations) > 1}


def route_adjacencies(routes):
    candidates = defaultdict(list)
    for train, stops in routes.items():
        for start, end in pairwise(stops):
            pair = base.unique_pair(start.station, end.station)
            candidates[pair].append((train, start.serial, end.serial, start.station, end.station, end.distance - start.distance))
    return candidates


def graph_audit(schedule_path, topology_path, routes, zones):
    serial_pairs = route_adjacencies(routes)
    raw_routes = defaultdict(list)
    with base.csv_rows(schedule_path, base.SCHEDULE) as rows:
        for serial, train, _, station, _, distance, arrival, departure in rows:
            raw_routes[train].append(base.Stop(int(serial), station, int(distance), base.clock_minutes(arrival), base.clock_minutes(departure)))
    file_pairs = route_adjacencies(raw_routes)
    graph = nx.Graph()
    counts = Counter()
    weight_residuals = Counter()
    nonpositive, weights = [], []
    with base.csv_rows(topology_path, base.TOPOLOGY) as rows:
        for start, end, distance, ntrains in rows:
            pair = base.unique_pair(start, end)
            distance, ntrains = int(distance), int(ntrains)
            graph.add_edge(start, end)
            counts["ntrains_equals_file_order_scheduled_passages"] += ntrains == len(file_pairs.get(pair, []))
            visits = serial_pairs.get(pair, [])
            if not visits:
                counts["topology_pairs_absent_in_serial_order"] += 1
            else:
                distinct = len({visit[0] for visit in visits})
                residual = ntrains - distinct
                weight_residuals[residual] += 1
                counts["edges_used_both_directions_in_schedule"] += any(v[3:5] == (start, end) for v in visits) and any(v[3:5] == (end, start) for v in visits)
                counts["ntrains_equals_scheduled_passages"] += ntrains == len(visits)
                if residual and len(weights) < 10:
                    weights.append({"edge": pair, "ntrains": ntrains, "distinct_scheduled_trains": distinct, "scheduled_passages": len(visits)})
            if distance <= 0:
                nonpositive.append({"edge": (start, end), "distance_km": distance, "ntrains": ntrains,
                                    "serial_order_visits": visits})
    components = sorted((sorted(component) for component in nx.connected_components(graph)), key=lambda x: (-len(x), x))
    supplied_pairs = {base.unique_pair(a, b) for a, b in graph.edges}
    missing = sorted(set(serial_pairs) - supplied_pairs)
    return {
        "counts": dict(counts), "missing_serial_order_edges": [
            {"pair": pair, "serial_order_visits": serial_pairs[pair], "file_order_visits": file_pairs.get(pair, []),
             "shortest_hops_in_supplied_graph": nx.shortest_path_length(graph, *pair) if nx.has_path(graph, *pair) else None}
            for pair in missing
        ],
        "unique_pairs_in_schedule_file_order": len(file_pairs),
        "unique_pairs_in_schedule_serial_order": len(serial_pairs),
        "file_order_pairs_match_topology_exactly": set(file_pairs) == supplied_pairs,
        "train_16545_file_order_near_serial_collision": [
            [s.serial, s.station, s.distance] for s in raw_routes["16545"] if 17 <= s.serial <= 30
        ],
        "nonpositive_edges": nonpositive,
        "components": [{"stations": len(component), "edges": graph.subgraph(component).number_of_edges(),
                        "zone_counts": dict(Counter(zones[station] for station in component)),
                        "members_if_small": component if len(component) < 20 else None} for component in components],
        "ntrains_minus_distinct_scheduled_trains": dict(weight_residuals), "weight_mismatch_examples": weights,
        "duplicate_route_serials": {train: collisions for train, stops in routes.items()
                                    if (collisions := serial_collisions(stops))},
        "repeated_route_station_trains": [train for train, stops in routes.items()
                                          if len({stop.station for stop in stops}) < len(stops)],
        "repeated_station_visit_examples": {
            train: {station: [s.serial for s in stops if s.station == station]
                    for station, count in Counter(s.station for s in stops).items() if count > 1}
            for train, stops in routes.items() if train in ("16546", "17030")
        },
        "train_13212_local_topology": {
            "TMA_is_endpoint": "TMA" in graph, "TMA_is_in_zone_mapping": "TMA" in zones,
            "JJP_GGH_direct_edge": graph.get_edge_data("JJP", "GGH") is not None,
            "local_schedule": [stop.station for stop in routes["13212"]],
        },
    }


def fetch(url, cap):
    request = Request(url, headers={"User-Agent": "DH-STGN-dataset-audit", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=25) as response:
        contents = response.read(cap + 1)
        if len(contents) > cap:
            raise ValueError(f"Response exceeded size limit for {url}")
        return contents


def stream_train_objects(stream):
    """Decode one top-level train object at a time and reject duplicate JSON keys."""
    def unique_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate nested JSON key")
        return obj

    decoder = json.JSONDecoder(object_pairs_hook=unique_keys)
    chunk_size = 262_144
    remaining = stream.read(chunk_size).lstrip()

    def decode_part(text):
        while True:
            try:
                return decoder.raw_decode(text), text
            except json.JSONDecodeError:
                more = stream.read(chunk_size)
                if not more or len(text) > 8_000_000:
                    raise
                text += more

    def next_token(text):
        text = text.lstrip()
        while not text:
            more = stream.read(chunk_size)
            if not more:
                return ""
            text = more.lstrip()
        return text

    if not remaining.startswith("{"):
        raise ValueError("Expected the root JSON object")
    remaining = next_token(remaining[1:])
    seen = set()
    if remaining.startswith("}"):
        remaining = remaining[1:]
    else:
        while True:
            (train, end), remaining = decode_part(remaining)
            remaining = next_token(remaining[end:])
            if not isinstance(train, str) or train in seen or not remaining.startswith(":"):
                raise ValueError(f"Malformed or duplicate train key {train!r}")
            seen.add(train)
            (dates, end), remaining = decode_part(next_token(remaining[1:]))
            if not isinstance(dates, dict):
                raise ValueError(f"Expected date object for train {train}")
            yield train, dates
            remaining = next_token(remaining[end:])
            if remaining.startswith("}"):
                remaining = remaining[1:]
                break
            if not remaining.startswith(","):
                raise ValueError("Expected a comma between train keys")
            remaining = next_token(remaining[1:])
    if next_token(remaining):
        raise ValueError("Unexpected contents after the root JSON object")


@lru_cache(maxsize=4096)
def nested_delay(text):
    match = re.fullmatch(r"(?:(\d+)H\s*)?(?:(\d+)M)?(?:\s+Late)?", text, flags=re.IGNORECASE)
    if match is None:
        return None
    hours, minutes = match.groups()
    if hours is None and minutes is None:
        return None
    return int(hours or 0) * 60 + int(minutes or 0)


@lru_cache(maxsize=128)
def nested_date(text):
    return datetime.strptime(text, "%d-%m-%Y").date().isoformat()


def compare_nested(stream, observations):
    counts, examples, residual_spellings = Counter(), defaultdict(list), Counter()
    counts.update({"nested_only_stops": 0, "flat_only_stops": 0, "nested_invalid_record_shape": 0,
                   "nested_unparsed_delay_records": 0, "trains_with_no_nested_observations": 0})
    with base.csv_rows(observations, base.OBSERVATIONS) as reader:
        csv_trains = groupby(reader, key=lambda row: row[0])
        for train, dates in stream_train_objects(stream):
            counts["nested_train_keys"] += 1
            if any(dates.values()):
                csv_train, rows = next(csv_trains)
                if csv_train != train:
                    raise ValueError(f"Train order mismatch between nested and flattened data: {train} vs {csv_train}")
                by_key = {(row[1], row[2]): row for row in rows}
            else:
                by_key = {}
                counts["trains_with_no_nested_observations"] += 1
            for raw_date, stations in dates.items():
                day = nested_date(raw_date)
                counts["nested_train_date_keys"] += 1
                counts["nested_empty_train_date_keys"] += not stations
                for station, cells in stations.items():
                    counts["nested_stop_records"] += 1
                    if len(cells) != 6 or any(not isinstance(cell, str) for cell in cells):
                        counts["nested_invalid_record_shape"] += 1
                        base.example(examples, "invalid_nested_shape", [train, raw_date, station, cells])
                        continue
                    sa, aa, da, sd, ad, dd = cells
                    counts["nested_delay_text_equal"] += da == dd
                    if da != dd:
                        base.example(examples, "nested_delay_text_difference", [train, raw_date, station, cells])
                    arrival, departure = nested_delay(da), nested_delay(dd)
                    if arrival is None or departure is None:
                        counts["nested_unparsed_delay_records"] += 1
                        for value in (da, dd):
                            if nested_delay(value) is None:
                                residual_spellings[value] += 1
                    else:
                        counts["nested_numeric_delays_equal"] += arrival == departure
                    clocks = tuple(map(base.clock_minutes, (sa, aa, sd, ad)))
                    if None not in clocks:
                        ca, observed_a, cd, observed_d = clocks
                        counts["nested_testable_dwell_records"] += 1
                        counts["nested_equal_dwell_modulo_day"] += (cd - ca - observed_d + observed_a) % DAY == 0
                    csv = by_key.pop((day, station), None)
                    if csv is None:
                        counts["nested_only_stops"] += 1
                        base.example(examples, "nested_only_stops", [train, raw_date, station, cells])
                        continue
                    counts["joined_stops"] += 1
                    counts["joined_clock_fields_exact"] += (sa, aa, sd, ad) == (csv[3], csv[4], csv[6], csv[7])
                    if arrival is not None and departure is not None:
                        counts["joined_testable_delay_fields"] += 1
                        if (arrival, departure) == (decimal_delay(csv[5]), decimal_delay(csv[8])):
                            counts["joined_numeric_delay_fields_exact"] += 1
                        else:
                            base.example(examples, "numeric_flattening_difference", [train, raw_date, station, cells, csv])
            counts["flat_only_stops"] += len(by_key)
        for _, rows in csv_trains:
            counts["flat_only_stops"] += sum(1 for _ in rows)
    return {"counts": dict(counts), "examples": dict(examples), "unparsed_delay_spellings": dict(residual_spellings)}


def archive_at_commit(commit):
    url = f"https://raw.githubusercontent.com/{REPO}/{commit['commit']}/{ARCHIVE}"
    headers = {"User-Agent": "DH-STGN-dataset-audit", "Accept-Encoding": "identity"}
    try:
        with urlopen(Request(url, headers=headers, method="HEAD"), timeout=15) as response:
            archive_size = int(response.headers["Content-Length"])
        start = max(0, archive_size - 65_557)
        request = Request(url, headers={**headers, "Range": f"bytes={start}-{archive_size - 1}"})
        with urlopen(request, timeout=15) as response:
            if response.status != 206:
                return {"bytes": archive_size, "status": f"archive byte range unavailable (HTTP {response.status})"}
            tail = response.read(65_558)
            if response.headers["Content-Range"] != f"bytes {start}-{archive_size - 1}/{archive_size}":
                return {"bytes": archive_size, "status": "archive byte response did not match requested range"}
        with zipfile.ZipFile(io.BytesIO(tail)) as archive:
            members = [{"name": member.filename, "bytes": member.file_size, "crc32": f"{member.CRC:08x}"}
                       for member in archive.infolist() if not member.is_dir()]
        return {"bytes": archive_size, "members": members}
    except (OSError, ValueError, TypeError, zipfile.BadZipFile) as error:
        return {"status": str(error)}


def inspect_history():
    url = f"https://github.com/{REPO}/commits/main.atom"
    try:
        feed = ElementTree.fromstring(fetch(url, 250_000))
        ns = {"a": "http://www.w3.org/2005/Atom"}
        commits = [{"commit": entry.findtext("a:id", namespaces=ns).rsplit("/", 1)[-1],
                    "date_utc": entry.findtext("a:updated", namespaces=ns),
                    "subject": entry.findtext("a:title", namespaces=ns).strip()}
                   for entry in feed.findall("a:entry", ns)]
        pinned_index = next(i for i, commit in enumerate(commits) if commit["commit"] == OFFICIAL_SHA)
        commits = commits[pinned_index:]
        with ThreadPoolExecutor(max_workers=4) as pool:
            archives = list(pool.map(archive_at_commit, commits))
        for commit, archive in zip(commits, archives):
            commit["archive_directory"] = archive
        return {"url": url, "commits": commits}
    except (URLError, TimeoutError, StopIteration, ElementTree.ParseError) as error:
        return {"url": url, "access_error": str(error)}


def inspect_supplement():
    url = "https://datahubkgp.org/datasets/79deb8a0a7d361bb4f27"
    try:
        landing = fetch(url, 500_000).decode("utf-8", errors="replace")
    except (OSError, ValueError) as error:
        return {"url": url, "access_error": str(error)}
    title = re.search(r"<title[^>]*>(.*?)</title>", landing, flags=re.I | re.S)
    download = re.search(r'href="(https://api\.datahubkgp\.org/api/public/v1/dataset/[^"<> ]+/download[^"<> ]*)"', landing)
    return {"url": url, "landing_page_title": title.group(1).strip() if title else None,
            "describes_hierarchical_scheduled_and_actual_times": "hierarchical structure, capturing scheduled and actual" in landing,
            "lists_public_download": download is not None}


def inspect_official(local_files, observation_path):
    origin = f"https://raw.githubusercontent.com/{REPO}/{OFFICIAL_SHA}"
    readme = fetch(origin + "/README.md", 100_000)
    compressed = fetch(origin + "/" + ARCHIVE, 32_000_000)
    local_names = {value["sha256"]: name for name, value in local_files.items()}
    members = []
    nested_results = None
    with zipfile.ZipFile(io.BytesIO(compressed)) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            if member.file_size > 150_000_000:
                raise ValueError(f"Member exceeds inspection limit: {member.filename}")
            with archive.open(member) as source:
                sha256 = hashlib.file_digest(source, "sha256").hexdigest()
            with archive.open(member) as source:
                prefix = source.read(220).decode("utf-8-sig")
            members.append({"name": member.filename, "bytes": member.file_size, "compressed_bytes": member.compress_size,
                            "sha256": sha256, "matching_local_filename": local_names.get(sha256),
                            "header_or_prefix": prefix.splitlines()[0]})
            if PurePosixPath(member.filename).name == NESTED:
                with io.TextIOWrapper(archive.open(member), encoding="utf-8") as source:
                    nested_results = compare_nested(source, observation_path)
    print("Official archive inspected, including nested delay records.", flush=True)
    return {
        "repository": "https://github.com/" + REPO, "pinned_commit": OFFICIAL_SHA,
        "history": inspect_history(),
        "readme": {"bytes": len(readme), "sha256": hashlib.sha256(readme).hexdigest(),
                   "matches_local_readme": readme == (base.RAW / "README.md").read_bytes()},
        "archive": {"url": origin + "/" + ARCHIVE, "bytes": len(compressed),
                    "sha256": hashlib.sha256(compressed).hexdigest(), "members": members},
        "nested_vs_local": nested_results,
        "supplementary_catalogue": inspect_supplement(),
    }


def investigate(include_official):
    before, paths = base.inventory()
    prior = json.loads(Path("reports/data_audit/summary.json").read_text(encoding="utf-8"))["raw_files"]
    zones, _ = base.audit_zones(paths["json_object"])
    routes, visits, _, _, _, schedules = base.audit_schedule(paths["schedule"])
    observations, windows = scan_observations(paths["observations"], routes, visits, zones)
    graph = graph_audit(paths["schedule"], paths["topology"], routes, zones)
    print(f"Local investigation scanned {observations['events']['rows']:,} stops.", flush=True)
    official = {"status": "skipped because --official was not supplied"}
    if include_official:
        try:
            official = inspect_official(before, paths["observations"])
        except (URLError, TimeoutError) as error:
            official = {"status": "network request failed", "error": str(error)}
    after, _ = base.inventory()
    if before != after:
        raise RuntimeError("Raw inventory changed during investigation")
    return {
        "raw_integrity": {"before": before, "after": after, "matches_task_1_inventory": before == prior},
        "official_provenance": official, "observations": observations, "station_windows": windows,
        "graph": graph, "static_schedule": {"counts": schedules["counts"], "examples": schedules["examples"],
                                             "candidate_last_departure_day_offsets": schedules["candidate_route_last_departure_day_offset_counts"]},
        "candidate_time_assumptions": {
            "date_anchor": "raw train/date key treated as the local service-origin day for comparisons",
            "dated_rollover": "assign next day on scheduled clock decrease in CSV row order; actual gaps remain signed",
            "static_rollover": "assign next day on scheduled clock decrease in route serial order",
            "actual_time": "candidate scheduled minute plus logged delay, with modulo-day agreement required",
            "station_cohort": "same uniquely static-aligned, clock-congruent arrival rows for scheduled and candidate actual grouping",
            "window_origin": "local midnight; disjoint windows use [start, end) with each candidate date evaluated on its own",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", action="store_true", help="Inspect the pinned official archive in memory")
    parser.add_argument("--output", type=Path, default=Path("reports/data_audit/critical_investigation.json"))
    args = parser.parse_args()
    target = args.output.resolve()
    if not target.is_relative_to(Path("reports/data_audit").resolve()):
        parser.error("Output must be under reports/data_audit")
    result = investigate(args.official)
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
