"""Read-only audit of the local RSTGCN release. Run from the repository root."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from itertools import groupby, pairwise
from pathlib import Path
from statistics import median
from time import perf_counter


DAY = 1440
THRESHOLDS = (15, 30, 60, 120, 360, DAY)
SAMPLE_LIMIT = 5
RAW = Path("data/raw")
SCHEDULE = "stnSerialNumber,trainNumber,trainName,station_code,station_name,distance,arrivalTime,departureTime"
TOPOLOGY = "from,to,distance,ntrains"
OBSERVATIONS = "train,date,station,sch_arr,act_arr,arr_delay,sch_dep,act_dep,dep_delay"
ROLE_BY_HEADER = {SCHEDULE: "schedule", TOPOLOGY: "topology", OBSERVATIONS: "observations"}
TRAIN_CODE = re.compile(r"[0-9]{5}")
STATION_CODE = re.compile(r"[A-Z0-9]+")
CLOCK = re.compile(r"(0[1-9]|1[0-2]):([0-5][0-9]) ([AP]M)")
MISSING = {"", "na", "n/a", "nan", "null", "none", "-", "--", "---"}


def inventory():
    files, roles = {}, {}
    for path in sorted(RAW.iterdir()):
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            size = stream.tell()
            stream.seek(0)
            prefix = stream.read(512)
        header = prefix.splitlines()[0].decode("utf-8-sig") if prefix else ""
        role = ROLE_BY_HEADER.get(header)
        if path.suffix.lower() == ".md":
            role = "readme"
        elif prefix.lstrip().startswith(b"{"):
            role = "json_object"
        if role:
            if role in roles:
                raise ValueError(f"Multiple files for {role}")
            roles[role] = path
        files[path.name] = {"bytes": size, "sha256": sha256, "role": role}
    return files, roles


@contextmanager
def csv_rows(path, header):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader) != header.split(","):
            raise ValueError(f"Unexpected header in {path}")
        yield reader


class CsvAudit:
    def __init__(self, header):
        self.columns = header.split(",")
        self.result = {
            "columns": self.columns,
            "records": 0,
            "wrong_width": 0,
            "blank_fields": dict.fromkeys(self.columns, 0),
            "other_missing_tokens": dict.fromkeys(self.columns, 0),
            "other_missing_token_spellings": {},
            "fields_with_outer_whitespace": dict.fromkeys(self.columns, 0),
            "samples": [],
        }

    def rows(self, reader):
        for row in reader:
            self.result["records"] += 1
            if len(row) != len(self.columns):
                self.result["wrong_width"] += 1
                continue
            if len(self.result["samples"]) < SAMPLE_LIMIT:
                self.result["samples"].append(row)
            for column, value in zip(self.columns, row):
                stripped = value.strip()
                if value != stripped:
                    self.result["fields_with_outer_whitespace"][column] += 1
                if not stripped:
                    self.result["blank_fields"][column] += 1
                elif stripped.casefold() in MISSING:
                    self.result["other_missing_tokens"][column] += 1
                    tokens = self.result["other_missing_token_spellings"].setdefault(column, Counter())
                    tokens[stripped] += 1
            yield tuple(row)


@lru_cache(maxsize=2048)
def clock_minutes(value):
    match = CLOCK.fullmatch(value)
    if match is None:
        return None
    hour, minute, half = match.groups()
    return int(hour) % 12 * 60 + int(minute) + (720 if half == "PM" else 0)


@lru_cache(maxsize=128)
def iso_date(value):
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.isoformat() == value else None


def example(samples, name, value):
    if len(samples[name]) < SAMPLE_LIMIT:
        samples[name].append(value)


def parse_integer(value):
    return int(value) if re.fullmatch(r"[+-]?[0-9]+", value) else None


def span(values):
    return {"min": min(values), "max": max(values)} if values else None


def unique_pair(start, end):
    return tuple(sorted((start, end)))


def audit_zones(path):
    # The only JSON object is below 100 KB. Preserve pairs to detect duplicate keys.
    with path.open(encoding="utf-8-sig") as stream:
        entries = json.load(stream, object_pairs_hook=list)
    if not isinstance(entries, list) or any(
        not isinstance(entry, tuple) or not isinstance(entry[1], str) for entry in entries
    ):
        raise ValueError("Expected a flat station-to-zone JSON object")
    mapping = dict(entries)
    return mapping, {
        "pairs": len(entries),
        "duplicate_keys": len(entries) - len(mapping),
        "stations": len(mapping),
        "zones": dict(Counter(mapping.values())),
        "invalid_station_codes": sum(not STATION_CODE.fullmatch(key) for key in mapping),
        "blank_zones": sum(not value.strip() for value in mapping.values()),
        "sample": entries[:SAMPLE_LIMIT],
    }


@dataclass(slots=True)
class Stop:
    serial: int
    station: str
    distance: int
    arrival: int
    departure: int
    arrival_offset: int | None = None
    departure_offset: int | None = None


def audit_schedule(path):
    audit = CsvAudit(SCHEDULE)
    counts, samples = Counter(), defaultdict(list)
    routes, train_names, station_names = defaultdict(list), defaultdict(set), defaultdict(set)
    exact_rows = set()
    distances = set()
    with csv_rows(path, SCHEDULE) as reader:
        for row in audit.rows(reader):
            sequence, train, name, station, station_name, distance, arr, dep = row
            counts["exact_duplicate_rows"] += row in exact_rows
            exact_rows.add(row)
            counts["invalid_train_codes"] += not bool(TRAIN_CODE.fullmatch(train))
            counts["invalid_station_codes"] += not bool(STATION_CODE.fullmatch(station))
            train_names[train].add(name)
            if station_name:
                station_names[station].add(station_name)
            serial, distance = parse_integer(sequence), parse_integer(distance)
            arrival, departure = clock_minutes(arr), clock_minutes(dep)
            counts["invalid_serials"] += serial is None or serial < 1
            counts["invalid_distances"] += distance is None
            counts["invalid_arrival_clocks"] += arrival is None
            counts["invalid_departure_clocks"] += departure is None
            if None not in (serial, distance, arrival, departure):
                routes[train].append(Stop(serial, station, distance, arrival, departure))
                distances.add(distance)

    lookup, route_edges = {}, defaultdict(set)
    segment_distance = defaultdict(set)
    station_set, final_day, duration = set(), Counter(), []
    for train, stops in routes.items():
        serials = [stop.serial for stop in stops]
        counts["trains_out_of_file_sequence"] += serials != sorted(serials)
        stops.sort(key=lambda stop: stop.serial)
        counts["trains_without_contiguous_unique_serials"] += sorted(serials) != list(range(1, len(stops) + 1))
        counts["extra_rows_per_train_serial"] += len(serials) - len(set(serials))
        station_set.update(stop.station for stop in stops)
        counts["equal_origin_arrival_departure_clock"] += stops[0].arrival == stops[0].departure
        counts["equal_destination_arrival_departure_clock"] += stops[-1].arrival == stops[-1].departure
        if len({time for stop in stops for time in (stop.arrival, stop.departure)}) == 1:
            counts["routes_with_all_clocks_equal"] += 1
            example(samples, "route_with_all_clocks_equal", [train, len(stops), stops[0].station, stops[-1].station])
        previous, offset = 0, 0
        for stop in stops:
            lookup.setdefault((train, stop.station), []).append(stop)
            counts["negative_cumulative_distance"] += stop.distance < 0
            counts["equal_arrival_departure_clocks"] += stop.arrival == stop.departure
            counts["clock_drop_at_station_arrival"] += stop.arrival < previous
            if stop.arrival < previous:
                offset += DAY
            stop.arrival_offset = stop.arrival + offset
            counts["clock_drop_within_stop"] += stop.departure < stop.arrival
            if stop.departure < stop.arrival:
                offset += DAY
            stop.departure_offset = stop.departure + offset
            dwell = stop.departure_offset - stop.arrival_offset
            if dwell >= 60:
                counts["candidate_scheduled_dwell_ge_60_min"] += 1
                example(samples, "long_candidate_dwell", [train, stop.serial, stop.station, dwell])
            previous = stop.departure
        elapsed = stops[-1].arrival_offset - stops[0].departure_offset
        final_day[offset // DAY] += 1
        duration.append(elapsed)
        if elapsed >= 2 * DAY:
            example(samples, "candidate_duration_ge_48h", [train, stops[0].station, stops[-1].station, elapsed, offset // DAY])
        if elapsed == 0:
            counts["zero_candidate_route_duration"] += 1
        for start, end in pairwise(stops):
            difference = end.distance - start.distance
            counts["negative_distance_steps"] += difference < 0
            counts["zero_distance_steps"] += difference == 0
            counts["self_steps"] += start.station == end.station
            pair = unique_pair(start.station, end.station)
            route_edges[pair].add(train)
            segment_distance[pair].add(difference)

    repeated = {key: [stop.serial for stop in stops] for key, stops in lookup.items() if len(stops) > 1}
    result = audit.result | {
        "trains": len(routes), "stations": len(station_set), "counts": dict(counts),
        "leading_zero_train_ids": sum(train.startswith("0") for train in routes),
        "train_name_variants": sum(len(names) > 1 for names in train_names.values()),
        "station_name_variants": sum(len(names) > 1 for names in station_names.values()),
        "cumulative_distance_range": span(distances),
        "extra_rows_per_train_station": sum(len(serials) - 1 for serials in repeated.values()),
        "repeated_train_station_keys": len(repeated),
        "repeated_train_station_examples": [[*key, serials] for key, serials in list(repeated.items())[:SAMPLE_LIMIT]],
        "stops_per_train_range": span([len(stops) for stops in routes.values()]),
        "candidate_route_last_departure_day_offset_counts": dict(final_day),
        "candidate_route_elapsed_minutes_range": span(duration),
        "candidate_route_duration_ge_24h": sum(minutes >= DAY for minutes in duration),
        "candidate_route_duration_ge_48h": sum(minutes >= 2 * DAY for minutes in duration),
        "examples": dict(samples),
    }
    return routes, lookup, route_edges, segment_distance, station_set, result


def audit_topology(path, route_edges, segment_distance):
    audit = CsvAudit(TOPOLOGY)
    exact_rows, ordered, undirected = set(), set(), set()
    distances, train_counts = set(), set()
    neighbors = defaultdict(set)
    counts, samples = Counter(), defaultdict(list)
    with csv_rows(path, TOPOLOGY) as reader:
        for row in audit.rows(reader):
            start, end, distance, ntrains = row
            key, pair = (start, end), unique_pair(start, end)
            counts["invalid_endpoint_codes"] += sum(not STATION_CODE.fullmatch(code) for code in key)
            counts["exact_duplicate_rows"] += row in exact_rows
            counts["extra_ordered_pair_rows"] += key in ordered
            counts["extra_unordered_pair_rows"] += pair in undirected
            counts["self_loops"] += start == end
            exact_rows.add(row)
            ordered.add(key)
            undirected.add(pair)
            neighbors[start].add(end)
            neighbors[end].add(start)
            distance, ntrains = parse_integer(distance), parse_integer(ntrains)
            counts["invalid_distances"] += distance is None
            counts["invalid_ntrains"] += ntrains is None
            if distance is not None:
                distances.add(distance)
                counts["negative_distances"] += distance < 0
                counts["zero_distances"] += distance == 0
                if distance <= 0:
                    example(samples, "nonpositive_distance", row)
            if ntrains is not None:
                train_counts.add(ntrains)
                counts["nonpositive_ntrains"] += ntrains <= 0
            if pair in route_edges:
                counts["ntrains_matches_distinct_scheduled_trains"] += len(route_edges[pair]) == ntrains
                counts["distance_matches_any_route_distance_delta"] += distance in segment_distance[pair]

    components = []
    remaining = set(neighbors)
    while remaining:
        pending = [remaining.pop()]
        size = 0
        while pending:
            fresh = neighbors[pending.pop()] & remaining
            remaining.difference_update(fresh)
            pending.extend(fresh)
            size += 1
        components.append(size)

    missing = set(route_edges) - undirected
    extra = undirected - set(route_edges)
    result = audit.result | {
        "stations": len(neighbors), "ordered_pairs": len(ordered), "unordered_pairs": len(undirected),
        "pairs_present_in_both_directions": sum(a != b and (b, a) in ordered for a, b in ordered) // 2,
        "component_sizes": sorted(components, reverse=True),
        "distance_range": span(distances), "ntrains_range": span(train_counts),
        "counts": dict(counts), "examples": dict(samples),
        "unique_scheduled_unordered_pairs": len(route_edges),
        "shared_unordered_pairs": len(undirected & set(route_edges)),
        "schedule_pairs_missing_from_topology": len(missing),
        "schedule_pairs_missing_examples": sorted(missing)[:SAMPLE_LIMIT],
        "topology_pairs_missing_from_schedule": len(extra),
        "topology_pairs_missing_examples": sorted(extra)[:SAMPLE_LIMIT],
    }
    return ordered, undirected, set(neighbors), result


class DelayAudit:
    def __init__(self):
        self.counts = Counter()
        self.distribution = Counter()
        self.mismatch_values = Counter()

    def add(self, scheduled, actual, delay):
        self.counts["missing_scheduled_clocks"] += scheduled is None
        self.counts["missing_actual_clocks"] += actual is None
        self.counts["invalid_or_missing_delays"] += delay is None
        if delay is None:
            return False
        self.distribution[delay] += 1
        if scheduled is None or actual is None:
            return False
        self.counts["testable_clock_delay_records"] += 1
        difference = actual - scheduled
        self.counts["actual_clock_earlier_than_scheduled_clock"] += difference < 0
        consistent = (difference - delay) % DAY == 0
        self.counts["clock_delay_match_modulo_day"] += consistent
        self.counts["clock_delay_mismatch_modulo_day"] += not consistent
        if not consistent:
            self.mismatch_values[delay] += 1
            residual = (difference - delay) % DAY
            self.counts["clock_delay_mismatch_one_minute_modulo_day"] += residual in (1, DAY - 1)
            self.counts["clock_delay_mismatch_actual_one_minute_later_modulo_day"] += residual == 1
        return consistent

    def summary(self):
        distribution = self.distribution
        total = distribution.total()
        targets = ((total - 1) // 2, total // 2, math.ceil(total * 0.90) - 1, math.ceil(total * 0.95) - 1,
                   math.ceil(total * 0.99) - 1)
        picked = [None] * len(targets)
        cumulative = 0
        for value, count in sorted(distribution.items()):
            for index, target in enumerate(targets):
                if cumulative <= target < cumulative + count:
                    picked[index] = value
            cumulative += count
        return {
            "valid_numeric_records": total, "minutes_range": span(distribution),
            "zero": distribution[0], "negative": sum(count for value, count in distribution.items() if value < 0),
            "fractional": sum(count for value, count in distribution.items() if not value.is_integer()),
            "mean": sum(value * count for value, count in distribution.items()) / total if total else None,
            "median": median(picked[:2]) if total else None,
            "nearest_rank_percentiles": dict(zip(("p90", "p95", "p99"), picked[2:])),
            "records_at_or_above_minutes": {
                threshold: sum(count for value, count in distribution.items() if value >= threshold)
                for threshold in THRESHOLDS
            },
            "clock_checks": dict(self.counts),
            "mismatch_by_reported_delay_top10": self.mismatch_values.most_common(10),
        }


@lru_cache(maxsize=4096)
def parse_delay(raw):
    try:
        parsed = float(raw)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def audit_observations(path, routes, lookup, ordered_edges, edges, zones):
    audit = CsvAudit(OBSERVATIONS)
    arrival, departure = DelayAudit(), DelayAudit()
    counts, samples = Counter(), defaultdict(list)
    days, run_days, run_sizes = Counter(), Counter(), Counter()
    station_rows, train_runs, unmatched_stations = Counter(), Counter(), Counter()
    run_keys, station_hour, actual_date_candidates = set(), Counter(), Counter()
    max_arrival = -math.inf
    with csv_rows(path, OBSERVATIONS) as reader:
        for (train, day), records in groupby(audit.rows(reader), key=lambda row: row[:2]):
            key = (train, day)
            if key in run_keys:
                raise ValueError(f"Noncontiguous train/date group {key}. Duplicate counts would be incomplete.")
            run_keys.add(key)
            run_days[day] += 1
            train_runs[train] += 1
            parsed_day = iso_date(day)
            counts["invalid_service_dates"] += parsed_day is None
            run = list(records)
            run_sizes[len(run)] += 1
            days[day] += len(run)
            counts["exact_duplicate_rows"] += len(run) - len(set(run))
            station_counts = Counter(row[2] for row in run)
            repeated_keys = {station for station, amount in station_counts.items() if amount > 1}
            counts["repeated_train_date_station_keys"] += len(repeated_keys)
            counts["extra_rows_per_train_date_station"] += len(run) - len(station_counts)
            if repeated_keys:
                counts["groups_with_repeated_station_keys"] += 1
                example(samples, "repeated_train_date_station", [train, day, sorted(repeated_keys)])
            stations_in_schedule = set()
            previous_row, previous_actual_departure = None, None
            serials, previous_station = [], None
            run_clock_drop, run_actual_inversion = False, False
            for row in run:
                _, _, station, sch_arr, act_arr, arr_value, sch_dep, act_dep, dep_value = row
                station_rows[station] += 1
                counts["invalid_train_codes"] += not bool(TRAIN_CODE.fullmatch(train))
                counts["invalid_station_codes"] += not bool(STATION_CODE.fullmatch(station))
                counts["no_zone_rows"] += station not in zones
                counts["equal_scheduled_arrival_departure_clocks"] += sch_arr == sch_dep
                if previous_station is not None:
                    counts["consecutive_observed_pairs"] += 1
                    pair = previous_station, station
                    counts["observed_pairs_match_ordered_topology"] += pair in ordered_edges
                    counts["observed_pairs_match_unordered_topology"] += unique_pair(*pair) in edges
                previous_station = station

                arr_schedule, arr_actual = clock_minutes(sch_arr), clock_minutes(act_arr)
                dep_schedule, dep_actual = clock_minutes(sch_dep), clock_minutes(act_dep)
                arr_delay, dep_delay = parse_delay(arr_value), parse_delay(dep_value)
                arr_match = arrival.add(arr_schedule, arr_actual, arr_delay)
                dep_match = departure.add(dep_schedule, dep_actual, dep_delay)
                if arr_delay is not None and arr_delay > max_arrival:
                    samples["maximum_reported_arrival_delay"] = [row]
                    max_arrival = arr_delay
                if not arr_match:
                    example(samples, "arrival_clock_delay_mismatch", row)
                    if arr_delay:
                        example(samples, "nonzero_arrival_clock_delay_mismatch", row)
                if not dep_match:
                    example(samples, "departure_clock_delay_mismatch", row)
                if arr_delay is not None and dep_delay is not None:
                    counts["paired_numeric_labels"] += 1
                    counts["identical_numeric_arrival_departure_delays"] += arr_delay == dep_delay
                    counts["identical_arrival_departure_delay_text"] += arr_value == dep_value
                if None not in (arr_schedule, arr_actual, dep_schedule, dep_actual):
                    scheduled_dwell = (dep_schedule - arr_schedule) % DAY
                    actual_dwell = (dep_actual - arr_actual) % DAY
                    counts["actual_clocks_equal"] += arr_actual == dep_actual
                    counts["scheduled_dwell_modulo_day_matches_actual"] += scheduled_dwell == actual_dwell
                    if scheduled_dwell != actual_dwell:
                        example(samples, "dwell_disagreement", row)
                clock_drop = previous_row is not None and dep_schedule is not None and arr_schedule is not None and previous_row > arr_schedule
                if clock_drop:
                    counts["file_order_schedule_clock_drops_between_stops"] += 1
                    run_clock_drop = True
                previous_row = dep_schedule

                candidates = lookup.get((train, station), [])
                if not candidates:
                    unmatched_stations[station] += 1
                    counts["no_train_station_schedule_match"] += 1
                    example(samples, "missing_train_station_schedule_match", row)
                    previous_actual_departure = None
                    continue
                matches = [stop for stop in candidates if (stop.arrival, stop.departure) == (arr_schedule, dep_schedule)]
                counts["rows_on_repeated_route_stations"] += len(candidates) > 1
                if len(matches) != 1:
                    counts["no_unique_matching_scheduled_clock_pair"] += 1
                    counts["multiple_schedule_clock_pair_matches"] += len(matches) > 1
                    example(samples, "no_unique_matching_scheduled_clock_pair", [row, [stop.serial for stop in candidates]])
                    previous_actual_departure = None
                    continue
                stop = matches[0]
                counts["unique_schedule_clock_pair_matches"] += 1
                stations_in_schedule.add(stop.serial)
                serials.append(stop.serial)
                counts["uniquely_aligned_origin_rows"] += stop.serial == 1
                counts["uniquely_aligned_terminal_rows"] += stop.serial == routes[train][-1].serial
                if parsed_day is not None and arr_delay is not None:
                    hour = parsed_day.toordinal() * 24 + stop.arrival_offset // 60
                    station_hour[station, hour] += 1
                    counts["rows_in_candidate_scheduled_station_hours"] += 1
                    counts["aligned_rows_with_scheduled_arrival_after_key_date"] += stop.arrival_offset >= DAY
                actual_arrival = stop.arrival_offset + arr_delay if arr_match else None
                actual_departure = stop.departure_offset + dep_delay if dep_match else None
                if actual_arrival is not None and parsed_day is not None:
                    candidate_day = parsed_day + timedelta(days=int(actual_arrival // DAY))
                    actual_date_candidates[candidate_day.isoformat()] += 1
                    counts["candidate_actual_arrival_after_key_date"] += actual_arrival >= DAY
                    counts["candidate_actual_arrival_before_key_date"] += actual_arrival < 0
                if actual_arrival is not None and previous_actual_departure is not None and actual_arrival < previous_actual_departure:
                    counts["candidate_actual_arrival_before_previous_departure"] += 1
                    run_actual_inversion = True
                    example(samples, "candidate_cross_stop_time_inversion", [row, actual_arrival, previous_actual_departure])
                if actual_arrival is not None and actual_departure is not None and actual_departure < actual_arrival:
                    counts["candidate_actual_departure_before_arrival"] += 1
                previous_actual_departure = actual_departure
            if train in routes:
                counts["groups_covering_all_route_serials_with_matching_clocks"] += len(stations_in_schedule) == len(routes[train])
            else:
                counts["unknown_train_date_groups"] += 1
            counts["groups_with_nonincreasing_matched_serials"] += any(a >= b for a, b in pairwise(serials))
            counts["groups_with_file_order_clock_drops_between_stops"] += run_clock_drop
            counts["groups_with_candidate_cross_stop_time_inversion"] += run_actual_inversion

    bucket_sizes = Counter(station_hour.values())
    result = audit.result | {
        "train_numbers": len(train_runs), "station_codes": len(station_rows), "train_date_groups": len(run_keys),
        "date_key_range": span(days), "rows_per_date_key": dict(days), "groups_per_date_key": dict(run_days),
        "train_dates_per_train_range": span(train_runs.values()), "rows_per_group_range": span(run_sizes),
        "counts": dict(counts), "examples": dict(samples),
        "unmatched_stations_top10": unmatched_stations.most_common(10),
        "no_zone_station_codes": {station: count for station, count in station_rows.items() if station not in zones},
        "numeric_arrival_delay": arrival.summary(), "numeric_departure_delay": departure.summary(),
        "candidate_scheduled_station_hours": {
            "buckets_with_rows": len(station_hour), "one_row_buckets": bucket_sizes[1],
            "buckets_with_two_or_more_rows": len(station_hour) - bucket_sizes[1],
            "covered_stations": len({station for station, _ in station_hour}),
            "candidate_date_range": span({date.fromordinal(hour // 24).isoformat() for _, hour in station_hour}),
            "max_rows_per_nonempty_bucket": max(bucket_sizes, default=0),
        },
        "candidate_clock_consistent_actual_arrival": {
            "records": actual_date_candidates.total(), "date_range": span(actual_date_candidates),
            "rows_by_candidate_date": dict(actual_date_candidates),
        },
    }
    return set(train_runs), set(station_rows), result


def audit():
    started = perf_counter()
    files, roles = inventory()
    zones, zone_result = audit_zones(roles["json_object"])
    routes, lookup, route_edges, distances, route_stations, schedule_result = audit_schedule(roles["schedule"])
    ordered, edges, endpoints, topology_result = audit_topology(roles["topology"], route_edges, distances)
    trains, observed_stations, operational_result = audit_observations(
        roles["observations"], routes, lookup, ordered, edges, zones
    )
    route_steps = [(a.station, b.station) for stops in routes.values() for a, b in pairwise(stops)]
    return {
        "raw_files": files, "schedule": schedule_result, "topology": topology_result,
        "zone_mapping": zone_result, "observations": operational_result,
        "joins": {
            "schedule_zones_station_intersection": len(route_stations & zones.keys()),
            "topology_zones_station_intersection": len(endpoints & zones.keys()),
            "observations_zones_station_intersection": len(observed_stations & zones.keys()),
            "schedule_topology_station_intersection": len(route_stations & endpoints),
            "observations_topology_station_intersection": len(observed_stations & endpoints),
            "observations_schedule_station_intersection": len(observed_stations & route_stations),
            "train_ids_in_observations_not_schedule": sorted(trains - routes.keys()),
            "train_ids_in_schedule_not_observations": sorted(routes.keys() - trains),
            "stations_in_observations_not_schedule": sorted(observed_stations - route_stations),
            "stations_in_schedule_not_observations": sorted(route_stations - observed_stations),
            "stations_in_topology_not_zone_mapping": sorted(endpoints - zones.keys()),
            "stations_in_zone_mapping_not_topology": sorted(zones.keys() - endpoints),
            "scheduled_consecutive_stop_occurrences": len(route_steps),
            "scheduled_occurrences_match_ordered_topology": sum(step in ordered for step in route_steps),
            "scheduled_occurrences_match_unordered_topology": sum(unique_pair(*step) in edges for step in route_steps),
        },
        "elapsed_seconds": round(perf_counter() - started, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/data_audit/summary.json"))
    args = parser.parse_args()
    target = args.output.resolve()
    if target.is_relative_to(RAW.resolve()):
        parser.error("The output must be outside data/raw")
    result = audit()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} after scanning {result['observations']['records']:,} observations.")


if __name__ == "__main__":
    main()
