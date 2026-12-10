"""Preserve static visit order and match dated visits against the released clocks."""

from collections import Counter, defaultdict
from itertools import pairwise

from .schema_validation import clock_minutes, parse_int, valid_station, valid_train
from .source_loader import pad_fields
from .temporal_processing import scheduled_offsets


def schedule_records(source, zones):
    by_train = defaultdict(list)
    visits = []
    for ordinal, fields in source.records():
        serial, train, name, station, station_name, distance, arrival, departure = pad_fields(fields, 8)
        route = by_train[train]
        visit = {
            "source_row_number": ordinal,
            "train_number": train,
            "train_name": name,
            "station_code": station,
            "station_name": station_name,
            "route_serial_raw": serial,
            "route_serial": parse_int(serial),
            "route_file_order": len(route) + 1,
            "distance_from_origin_raw": distance,
            "distance_from_origin_km": parse_int(distance),
            "scheduled_arrival_clock_raw": arrival,
            "scheduled_departure_clock_raw": departure,
            "scheduled_arrival_clock_minute": clock_minutes(arrival),
            "scheduled_departure_clock_minute": clock_minutes(departure),
            "record_width_valid": len(fields) == 8,
            "valid_train_identifier": valid_train(train),
            "valid_station_identifier": valid_station(station),
            "station_mapped": station in zones,
            "raw_csv_fields_if_bad_width": None if len(fields) == 8 else list(fields),
        }
        route.append(visit)
        visits.append(visit)

    by_station = defaultdict(list)
    passages = Counter()
    for route in by_train.values():
        annotate_schedule(route)
        for visit in route:
            by_station[visit["train_number"], visit["station_code"]].append(visit)
        for first, second in pairwise(route):
            if first["valid_station_identifier"] and second["valid_station_identifier"]:
                passages[station_pair(first["station_code"], second["station_code"])] += 1
    return visits, by_station, passages


def station_pair(first, second):
    return (first, second) if first <= second else (second, first)


def annotate_schedule(route):
    serials = [visit["route_serial"] for visit in route]
    serial_counts = Counter(serials)
    station_counts = Counter(visit["station_code"] for visit in route)
    clock_pairs = [(row["scheduled_arrival_clock_minute"], row["scheduled_departure_clock_minute"])
                   if row["record_width_valid"] else (None, None) for row in route]
    clocks = {clock for pair in clock_pairs for clock in pair}
    constant = len(route) > 1 and len(clocks) == 1 and None not in clocks
    order_conflict = serials != list(range(1, len(route) + 1))
    serial_order = {}
    if all(serial is not None and serial > 0 and count == 1 for serial, count in serial_counts.items()):
        occurrences = Counter()
        for order, visit in enumerate(sorted(route, key=lambda row: row["route_serial"]), 1):
            station = visit["station_code"]
            occurrences[station] += 1
            serial_order[visit["route_serial"]] = (order, occurrences[station])

    occurrences = Counter()
    offsets = scheduled_offsets(clock_pairs)
    for visit, (arrival, departure) in zip(route, offsets, strict=True):
        serial, station = visit["route_serial"], visit["station_code"]
        occurrences[station] += 1
        rank, occurrence = serial_order.get(serial, (None, None))
        if constant or order_conflict:
            arrival = departure = None
        visit.update(
            route_serial_order=rank,
            station_occurrence_in_file_order=occurrences[station],
            station_occurrence_by_route_serial=occurrence,
            candidate_arrival_offset_minutes=arrival,
            candidate_departure_offset_minutes=departure,
            duplicate_route_serial=serial is not None and serial > 0 and serial_counts[serial] > 1,
            route_order_conflict=order_conflict,
            constant_clock_multistop_route=constant,
            repeated_station_in_route=station_counts[station] > 1,
        )


def align_visit(candidates, scheduled_arrival, scheduled_departure):
    if not candidates:
        return [], "station_absent_from_train"
    if scheduled_arrival is None or scheduled_departure is None:
        return [], "invalid_scheduled_clock"
    matches = [row for row in candidates if (row["scheduled_arrival_clock_minute"], row["scheduled_departure_clock_minute"])
               == (scheduled_arrival, scheduled_departure)]
    if len(matches) == 1:
        return matches, "matched"
    return matches, "ambiguous_visit" if matches else "clock_mismatch"


def align_group(rows, visit_index):
    matched = []
    for row in rows:
        candidates = visit_index.get((row["train_number"], row["station_code"]), ())
        matches, status = align_visit(candidates, row["scheduled_arrival_clock_minute"], row["scheduled_departure_clock_minute"])
        visit = matches[0] if len(matches) == 1 else None
        matched.append(visit)
        row.update(
            route_alignment_status=status,
            schedule_station_candidate_count=len(candidates),
            schedule_clock_candidate_rows=[match["source_row_number"] for match in matches],
            repeated_station_in_static_route=len(candidates) > 1,
            incoming_route_order_conflict=False,
            matched_schedule_source_row=visit and visit["source_row_number"],
            matched_schedule_route_file_order=visit and visit["route_file_order"],
            matched_schedule_route_serial=visit and visit["route_serial"],
            matched_schedule_route_serial_order=visit and visit["route_serial_order"],
            matched_schedule_station_occurrence=visit and visit["station_occurrence_by_route_serial"],
            matched_route_order_conflict=bool(visit and visit["route_order_conflict"]),
            matched_static_schedule_constant_clock=bool(visit and visit["constant_clock_multistop_route"]),
            static_scheduled_arrival_offset_minutes=visit and visit["candidate_arrival_offset_minutes"],
            static_scheduled_departure_offset_minutes=visit and visit["candidate_departure_offset_minutes"],
        )

    reused = Counter(visit["source_row_number"] for visit in matched if visit is not None)
    order_conflicts = set()
    for right, (first, second) in enumerate(pairwise(matched), 1):
        if first is None or second is None:
            continue
        first_serial, second_serial = first["route_serial"], second["route_serial"]
        if first_serial is not None and second_serial is not None and second_serial <= first_serial:
            rows[right]["incoming_route_order_conflict"] = True
            order_conflicts.update((right - 1, right))
    repeated = defaultdict(list)
    for index, row in enumerate(rows):
        visit = matched[index]
        row["schedule_visit_reused"] = visit is not None and reused[visit["source_row_number"]] > 1
        row["valid_route_alignment"] = (
            row["record_width_valid"] and row["valid_train_identifier"] and row["valid_station_identifier"]
            and visit is not None and visit["record_width_valid"] and not row["schedule_visit_reused"]
            and not row["matched_route_order_conflict"]
            and index not in order_conflicts
        )
        if row["repeated_station_in_observed_group"]:
            repeated[row["station_code"]].append(row)
        row["repeated_station_visit_distinct"] = False
    for occurrences in repeated.values():
        if all(row["valid_route_alignment"] for row in occurrences):
            for row in occurrences:
                row["repeated_station_visit_distinct"] = True
    return matched
