"""Record-preserving quality masks for observations, station metadata and topology."""

import re
from collections import Counter
from itertools import pairwise

from .route_alignment import align_group, station_pair
from .schema_validation import (
    CLOCK_KEYS, RAW_OBSERVATION_COLUMNS, clock_minutes, delay_minutes, missing,
    parse_date, parse_int, valid_station, valid_train,
)
from .source_loader import observation_groups, pad_fields
from .temporal_processing import MINUTES_PER_DAY, candidate_actual, clock_difference, scheduled_offsets, wall_time


def observation_id_prefix(release_id, source):
    return f"{release_id}:observations:{source.spec['sha256']}:"


def observation_records(source, release_id, zones, visit_index):
    prefix = observation_id_prefix(release_id, source)
    for (_, date_key), records in observation_groups(source):
        yield from prepare_group(records, prefix, date_key, zones, visit_index)


def prepare_group(records, prefix, date_key, zones, visit_index):
    exact_counts = Counter(raw for _, raw in records)
    stations = Counter(pad_fields(raw, 3)[2] for _, raw in records)
    seen = set()
    occurrences = Counter()
    date = parse_date(date_key)
    rows = []
    for position, (ordinal, raw) in enumerate(records, 1):
        row = dict(zip(RAW_OBSERVATION_COLUMNS, pad_fields(raw, len(RAW_OBSERVATION_COLUMNS)), strict=True))
        train, station = row["train_number"], row["station_code"]
        occurrences[station] += 1
        width_valid = len(raw) == len(RAW_OBSERVATION_COLUMNS)
        row.update(
            source_row_id=f"{prefix}{ordinal}",
            source_row_number=ordinal,
            date_key=date,
            run_source_position=position,
            observed_station_occurrence=occurrences[station] if not missing(station) else None,
            station_zone=zones.get(station),
            raw_csv_fields_if_bad_width=None if width_valid else list(raw),
            valid_train_identifier=valid_train(train),
            valid_station_identifier=valid_station(station),
            train_identifier_missing=missing(train),
            station_identifier_missing=missing(station),
            date_key_missing=missing(date_key),
            date_key_malformed=date is None and not missing(date_key),
            station_mapped=station in zones,
            record_width_valid=width_valid,
            exact_duplicate_record=exact_counts[raw] > 1,
            duplicate_excess_record=raw in seen,
            repeated_station_in_observed_group=stations[station] > 1 and not missing(station),
            date_key_semantics_unverified=True,
            candidate_timezone_unverified=True,
            candidate_event_day_ambiguous=True,
            independent_departure_provenance=False,
            observation_availability_verified=False,
            strict_historical_forecasting_eligible=False,
        )
        seen.add(raw)
        for clock in CLOCK_KEYS:
            token = row[f"{clock}_clock_raw"]
            parsed = clock_minutes(token)
            absent = missing(token)
            row[f"{clock}_clock_minute"] = parsed
            row[f"{clock}_clock_missing"] = absent
            row[f"{clock}_clock_malformed"] = not absent and parsed is None
        rows.append(row)

    matched = align_group(rows, visit_index)
    annotate_timestamps(rows)
    annotate_chronology(rows, matched)
    for row in rows:
        reason = reported_identity_exclusion(row)
        row["retrospective_reported_arrival_eligible"] = reason is None and row["valid_reported_arrival_label"]
        row["retrospective_reported_departure_eligible"] = reason is None and row["valid_reported_departure_label"]
        timing_reason = timing_exclusion(row, reason)
        row["retrospective_timing_first_exclusion"] = timing_reason or "eligible"
        row["retrospective_arrival_timing_eligible"] = timing_reason is None
    return rows


def annotate_timestamps(rows):
    clock_pairs = ((row["scheduled_arrival_clock_minute"], row["scheduled_departure_clock_minute"])
                   if row["record_width_valid"] else (None, None) for row in rows)
    offsets = list(scheduled_offsets(clock_pairs))
    multiday = any(departure is not None and departure >= 2 * MINUTES_PER_DAY for _, departure in offsets)
    previous_day = 0
    for row, (arrival, departure) in zip(rows, offsets, strict=True):
        static_arrival = row["static_scheduled_arrival_offset_minutes"]
        static_departure = row["static_scheduled_departure_offset_minutes"]
        bases_agree = None
        if None not in (arrival, departure, static_arrival, static_departure):
            bases_agree = (arrival, departure) == (static_arrival, static_departure)
        day = departure // MINUTES_PER_DAY if departure is not None else previous_day
        row.update(
            dated_scheduled_arrival_offset_minutes=arrival,
            dated_scheduled_departure_offset_minutes=departure,
            schedule_bases_agree=bases_agree,
            candidate_midnight_rollover=day > previous_day,
            candidate_multiday_run=multiday,
        )
        previous_day = day
        day_supported = bases_agree is True and row["valid_route_alignment"]
        scheduled_arrival = wall_time(row["date_key"], arrival) if day_supported else None
        scheduled_departure = wall_time(row["date_key"], departure) if day_supported else None
        row["candidate_scheduled_arrival"] = scheduled_arrival
        row["candidate_scheduled_departure"] = scheduled_departure
        row["valid_candidate_schedule_timestamps"] = scheduled_arrival is not None and scheduled_departure is not None
        annotate_label(row, "arrival", scheduled_arrival)
        annotate_label(row, "departure", scheduled_departure)
        row["valid_candidate_timestamps"] = (
            row["valid_candidate_schedule_timestamps"] and row["valid_candidate_arrival_timestamp"]
            and row["valid_candidate_departure_timestamp"]
        )


def annotate_label(row, event, schedule):
    token = row[f"{event}_delay_raw"]
    label = delay_minutes(token)
    difference, residue, residual = clock_difference(
        row[f"scheduled_{event}_clock_minute"], row[f"reported_actual_{event}_clock_minute"], label
    )
    candidate = candidate_actual(schedule, label, residual)
    absent = missing(token)
    row.update({
        f"{event}_delay_minutes": label,
        f"valid_reported_{event}_label": label is not None,
        f"{event}_label_missing": absent,
        f"{event}_label_malformed": label is None and not absent,
        f"{event}_clock_difference_minutes": difference,
        f"{event}_clock_difference_modulo_day_minutes": residue,
        f"{event}_clock_label_residual_modulo_day_minutes": residual,
        f"{event}_clock_label_disagrees": residual is not None and residual != 0,
        f"{event}_zero_label_clock_plus_one": label == 0 and residual == 1,
        f"{event}_whole_delay_days_unverified": label is not None and abs(label) >= MINUTES_PER_DAY,
        f"candidate_reported_actual_{event}": candidate,
        f"valid_candidate_{event}_timestamp": candidate is not None,
        f"verified_actual_{event}_timestamp": None,
        f"{event}_observation_available_at": None,
    })


def gap_minutes(previous, current):
    if previous is None or current is None:
        return None
    return int((current - previous).total_seconds() // 60)


def initialize_chronology(row):
    dwell = gap_minutes(row["candidate_reported_actual_arrival"], row["candidate_reported_actual_departure"])
    inversion = dwell is not None and dwell < 0
    row.update(
        previous_source_row_for_candidate_gap=None,
        candidate_cross_stop_gap_minutes=None,
        candidate_cross_stop_inversion=False,
        positive_to_zero_candidate_inversion=False,
        candidate_zero_time_positive_distance=False,
        candidate_within_stop_inversion=inversion,
        candidate_chronology_consistent=None if dwell is None else not inversion,
    )


def annotate_chronology(rows, matched):
    for row in rows:
        initialize_chronology(row)
    for (previous, current), (first_visit, second_visit) in zip(pairwise(rows), pairwise(matched), strict=True):
        gap = gap_minutes(previous["candidate_reported_actual_departure"], current["candidate_reported_actual_arrival"])
        if gap is None:
            continue
        # Candidate times already require both visits to be uniquely aligned.
        first_distance = first_visit["distance_from_origin_km"]
        second_distance = second_visit["distance_from_origin_km"]
        adjacent = second_visit["route_file_order"] == first_visit["route_file_order"] + 1
        positive_distance = adjacent and first_distance is not None and second_distance is not None and second_distance > first_distance
        zero_distance_time = gap == 0 and positive_distance
        current.update(
            previous_source_row_for_candidate_gap=previous["source_row_number"],
            candidate_cross_stop_gap_minutes=gap,
            candidate_cross_stop_inversion=gap < 0,
            positive_to_zero_candidate_inversion=gap < 0 and previous["departure_delay_minutes"] > 0
            and current["arrival_delay_minutes"] == 0,
            candidate_zero_time_positive_distance=zero_distance_time,
        )
        for row in (previous, current):
            row["candidate_chronology_consistent"] = (
                row["candidate_chronology_consistent"] is not False and gap >= 0 and not zero_distance_time
            )


def reported_identity_exclusion(row):
    if not row["record_width_valid"]:
        return "invalid_record_width"
    if not row["valid_train_identifier"] or not row["valid_station_identifier"] or row["date_key"] is None:
        return "invalid_identity_or_date"
    if not row["station_mapped"]:
        return "unmapped_station"
    if row["exact_duplicate_record"]:
        return "exact_duplicate"
    return None


def timing_exclusion(row, identity_reason):
    if identity_reason:
        return identity_reason
    if not row["valid_reported_arrival_label"]:
        return "invalid_reported_arrival_label"
    if row["route_alignment_status"] != "matched":
        return row["route_alignment_status"]
    if not row["valid_route_alignment"]:
        return "route_order_or_visit_reuse"
    if not row["valid_candidate_schedule_timestamps"]:
        return "unsupported_schedule_time"
    if row["arrival_whole_delay_days_unverified"]:
        return "unverified_whole_arrival_delay_days"
    if row["arrival_clock_label_disagrees"]:
        return "arrival_clock_label_disagrees"
    if not row["valid_candidate_arrival_timestamp"]:
        return "unsupported_actual_arrival_time"
    if row["candidate_chronology_consistent"] is None:
        return "chronology_unassessed"
    if row["candidate_chronology_consistent"] is False:
        return "candidate_chronology_conflict"
    return None


def topology_records(source, zones, passages):
    records, pair_counts = [], Counter()
    neighbors = {station: set() for station in zones}
    for ordinal, fields in source.records():
        first, second, distance_raw, passage_raw = pad_fields(fields, 4)
        valid_ids = valid_station(first) and valid_station(second)
        mapped = first in zones and second in zones
        pair = station_pair(first, second) if valid_ids else None
        self_edge = valid_ids and first == second
        connects = mapped and valid_ids and not self_edge
        if connects:
            neighbors[first].add(second)
            neighbors[second].add(first)
        if pair is not None:
            pair_counts[pair] += 1
        distance, count = parse_int(distance_raw), parse_int(passage_raw)
        schedule_count = passages.get(pair)
        records.append((pair, {
            "source_row_number": ordinal,
            "from_station_code": first,
            "to_station_code": second,
            "distance_raw": distance_raw,
            "distance_km": distance,
            "ntrains_raw": passage_raw,
            "ntrains": count,
            "record_width_valid": len(fields) == 4,
            "valid_station_identifiers": valid_ids,
            "mapped_endpoints": mapped,
            "valid_topology_distance": distance is not None and distance > 0,
            "valid_reported_passage_count": count is not None and count >= 0,
            "self_edge": self_edge,
            "released_connectivity_eligible": connects,
            "schedule_file_order_passages": schedule_count,
            "ntrains_matches_schedule_passages": schedule_count is not None and schedule_count == count,
            "raw_csv_fields_if_bad_width": None if len(fields) == 4 else list(fields),
        }))
    components = connected_components(neighbors)
    edges = []
    for pair, row in records:
        row["undirected_duplicate_edge"] = pair_counts[pair] > 1
        row["released_component_id"] = components[row["from_station_code"]][0] if row["released_connectivity_eligible"] else None
        edges.append(row)
    return edges, station_records(zones, components), {
        "schedule_pairs_absent_from_topology": len(passages.keys() - pair_counts.keys()),
        "topology_pairs_absent_from_schedule": len(pair_counts.keys() - passages.keys()),
        "unique_released_unordered_pairs": len(pair_counts),
    }


def connected_components(neighbors):
    remaining = set(neighbors)
    components = {}
    for station in sorted(neighbors):
        if station not in remaining:
            continue
        remaining.remove(station)
        reached = [station]
        for member in reached:
            fresh = neighbors[member] & remaining
            remaining.difference_update(fresh)
            reached.extend(fresh)
        for member in reached:
            components[member] = (station, len(reached))
    return components


def station_records(zones, components):
    return [{
        "source_entry_number": ordinal,
        "station_code": station,
        "station_zone": zone,
        "valid_station_identifier": valid_station(station),
        "valid_zone_token": re.fullmatch(r"[A-Z]+", zone) is not None,
        "released_component_id": components[station][0],
        "released_component_size": components[station][1],
    } for ordinal, (station, zone) in enumerate(zones.items(), 1)]
