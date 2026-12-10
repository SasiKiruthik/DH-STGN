"""Exact source parsers and Arrow contracts with a role for every column."""

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from functools import lru_cache

import pyarrow as pa


IDENTIFIER = "identifier"
STATIC = "static_metadata"
SCHEDULE = "schedule_information"
CANDIDATE = "candidate_temporal_information"
OBSERVATION = "retrospective_observation"
TARGET = "supervision_target"
AUDIT = "audit_only_diagnostic"
MASK = "quality_or_eligibility_mask"
CLOCK_KEYS = ("scheduled_arrival", "reported_actual_arrival", "scheduled_departure", "reported_actual_departure")
RAW_OBSERVATION_COLUMNS = ("train_number", "date_key_raw", "station_code", "scheduled_arrival_clock_raw",
                           "reported_actual_arrival_clock_raw", "arrival_delay_raw", "scheduled_departure_clock_raw",
                           "reported_actual_departure_clock_raw", "departure_delay_raw")

_TRAIN = re.compile(r"[0-9]{5}")
_STATION = re.compile(r"[A-Z0-9]+")
_CLOCK = re.compile(r"(0[1-9]|1[0-2]):([0-5][0-9]) (AM|PM)")
_INT = re.compile(r"[+-]?[0-9]+")
_DECIMAL = re.compile(r"[+-]?[0-9]+(?:\.[0-9]+)?")
_I32_MIN, _I32_MAX = -(2 ** 31), 2 ** 31 - 1


def missing(value):
    return value is None or not value.strip()


def valid_train(value):
    return value is not None and _TRAIN.fullmatch(value) is not None


def valid_station(value):
    return value is not None and _STATION.fullmatch(value) is not None


@lru_cache(maxsize=4096)
def clock_minutes(value):
    match = _CLOCK.fullmatch(value) if value is not None else None
    if match is None:
        return None
    hour, minute, half = match.groups()
    return int(hour) % 12 * 60 + int(minute) + (720 if half == "PM" else 0)


@lru_cache(maxsize=128)
def parse_date(value):
    if value is None:
        return None
    try:
        result = date.fromisoformat(value)
    except ValueError:
        return None
    return result if result.isoformat() == value else None


def parse_int(value):
    if value is None or not _INT.fullmatch(value):
        return None
    try:
        number = int(value)
    except ValueError:
        return None
    return number if _I32_MIN <= number <= _I32_MAX else None


@lru_cache(maxsize=8192)
def delay_minutes(value):
    if value is None or not _DECIMAL.fullmatch(value):
        return None
    try:
        parsed = Decimal(value)
    except InvalidOperation:
        return None
    if _I32_MIN <= parsed <= _I32_MAX and parsed == parsed.to_integral_value():
        return int(parsed)
    return None


def col(name, dtype, role, description, nullable=False):
    return pa.field(name, dtype, nullable=nullable,
                    metadata={"role": role, "definition": description, "forecast_input": "false"})


def schema(fields):
    return pa.schema(fields, metadata={"forecast_input_columns": "[]", "schema_version": "rstgcn_v1"})


def forecast_input_columns(table_schema):
    """Task 2 publishes an empty input contract for every table."""
    if (table_schema.metadata or {}).get(b"forecast_input_columns") != b"[]" or any(
        (field.metadata or {}).get(b"forecast_input") != b"false" for field in table_schema
    ):
        raise ValueError("Unexpected forecast input exposure in the RSTGCN v1 schema")
    return ()


TEXT, N16, N32, N64, FLAG = pa.string(), pa.int16(), pa.int32(), pa.int64(), pa.bool_()
# Parquet stores timestamps in milliseconds or finer; source clocks have minute precision.
WALL_TIME = pa.timestamp("ms")
EVIDENCE_TIME = pa.timestamp("ms", tz="UTC")

observations = [
    col("source_row_id", TEXT, IDENTIFIER, "Release ID, observations SHA-256 and one-based logical data row."),
    col("source_row_number", N64, IDENTIFIER, "One-based CSV record ordinal after the observation header."),
    col("train_number", TEXT, IDENTIFIER, "Original train identifier including any leading zeros.", True),
    col("date_key_raw", TEXT, IDENTIFIER, "Original date key for grouping the release records.", True),
    col("station_code", TEXT, IDENTIFIER, "Original station identifier including literal NAN.", True),
    col("date_key", pa.date32(), IDENTIFIER, "Parsed source key. It does not verify any event date.", True),
    col("run_source_position", N32, IDENTIFIER, "One-based observation file position within the train/date group."),
    col("observed_station_occurrence", N32, AUDIT, "Occurrence of the station code in observed group file order.", True),
    col("station_zone", TEXT, STATIC, "Zone in the released mapping, null if absent.", True),
    col("raw_csv_fields_if_bad_width", pa.list_(pa.field("element", TEXT)), AUDIT,
        "Exact parsed CSV field array for a recoverable record width violation.", True),
    col("route_alignment_status", TEXT, AUDIT, "Train, station and scheduled clock alignment outcome."),
    col("schedule_station_candidate_count", N32, AUDIT, "Number of static visits for this train and station."),
    col("schedule_clock_candidate_rows", pa.list_(pa.field("element", N64)), AUDIT,
        "Static schedule source row IDs matching both scheduled clocks."),
    col("matched_schedule_source_row", N64, AUDIT, "Unique static schedule source row if the clocks match.", True),
    col("matched_schedule_route_file_order", N32, AUDIT, "Matched position in the released train schedule file order.", True),
    col("matched_schedule_route_serial", N32, AUDIT, "Matched released serial value, even when the route order conflicts.", True),
    col("matched_schedule_route_serial_order", N32, AUDIT, "Matched rank by serial where all serials are unique and positive.", True),
    col("matched_schedule_station_occurrence", N32, AUDIT, "Matched station occurrence in reliably ordered schedule.", True),
    col("dated_scheduled_arrival_offset_minutes", N32, CANDIDATE, "Minimum nondecreasing schedule offset from raw group clocks.", True),
    col("dated_scheduled_departure_offset_minutes", N32, CANDIDATE, "Dated candidate departure offset from raw group clocks.", True),
    col("static_scheduled_arrival_offset_minutes", N32, CANDIDATE, "Candidate offset from the matched static route.", True),
    col("static_scheduled_departure_offset_minutes", N32, CANDIDATE, "Candidate offset from the matched static route.", True),
    col("schedule_bases_agree", FLAG, MASK, "Static and dated offsets agree for both clocks. Null when not both testable.", True),
]
for clock in CLOCK_KEYS:
    role = SCHEDULE if clock.startswith("scheduled") else OBSERVATION
    observations.extend((
        col(f"{clock}_clock_raw", TEXT, role, f"Exact source {clock.replace('_', ' ')} clock text.", True),
        col(f"{clock}_clock_minute", N16, role, "Parsed minute of day in the interval 0 through 1439.", True),
        col(f"{clock}_clock_missing", FLAG, MASK, "Clock token absent or blank."),
        col(f"{clock}_clock_malformed", FLAG, MASK, "Present clock token does not match the pinned clock grammar."),
        col(f"candidate_{clock}", WALL_TIME, CANDIDATE,
            "Assumed local wall time. Calendar day, timezone and publication time remain unverified.", True),
    ))
for event in ("arrival", "departure"):
    observations.extend((
        col(f"{event}_delay_raw", TEXT, TARGET, f"Exact released {event} delay text.", True),
        col(f"{event}_delay_minutes", N32, TARGET, f"The original reported {event} label parsed as exact signed integral minutes.", True),
        col(f"valid_reported_{event}_label", FLAG, MASK, "The released label parses as signed integral minutes."),
        col(f"{event}_label_missing", FLAG, MASK, "Delay token absent or blank."),
        col(f"{event}_label_malformed", FLAG, MASK, "Present delay token fails exact signed integral-minute parsing."),
        col(f"{event}_clock_difference_minutes", N16, AUDIT, "Actual clock minus scheduled clock without a day adjustment.", True),
        col(f"{event}_clock_difference_modulo_day_minutes", N16, AUDIT, "Clock difference reduced modulo 1,440 only.", True),
        col(f"{event}_clock_label_residual_modulo_day_minutes", N16, AUDIT, "Clock difference minus original label modulo 1,440.", True),
        col(f"{event}_clock_label_disagrees", FLAG, MASK, "Tested modulo-day residual is nonzero."),
        col(f"{event}_zero_label_clock_plus_one", FLAG, MASK, "Reported zero and tested one-minute residual."),
        col(f"{event}_whole_delay_days_unverified", FLAG, MASK, "Absolute numeric label is at least one day and elapsed days are unverified."),
        col(f"valid_candidate_{event}_timestamp", FLAG, MASK, "An actual clock has an exact clock-label match and supported candidate placement."),
        col(f"verified_actual_{event}_timestamp", EVIDENCE_TIME, OBSERVATION, "Verified independent event time. Unavailable for this release.", True),
        col(f"{event}_observation_available_at", EVIDENCE_TIME, OBSERVATION, "Verified publication or ingestion time. Unavailable for this release.", True),
    ))
observations.extend((
    col("valid_train_identifier", FLAG, MASK, "Identifier contains exactly five ASCII digits."),
    col("valid_station_identifier", FLAG, MASK, "Identifier contains uppercase ASCII letters or digits."),
    col("train_identifier_missing", FLAG, MASK, "Train identifier absent or blank."),
    col("station_identifier_missing", FLAG, MASK, "Station identifier absent or blank."),
    col("date_key_missing", FLAG, MASK, "Source date key absent or blank."),
    col("date_key_malformed", FLAG, MASK, "Present source date key fails exact ISO date parsing."),
    col("station_mapped", FLAG, MASK, "Observation station exists in the released zone mapping."),
    col("record_width_valid", FLAG, MASK, "CSV record has the expected number of fields."),
    col("exact_duplicate_record", FLAG, MASK, "All rows in each exact duplicate set, including the first."),
    col("duplicate_excess_record", FLAG, MASK, "An exact duplicate beyond the first row in file order."),
    col("repeated_station_in_observed_group", FLAG, MASK, "Station code occurs more than once in the observed train/date group."),
    col("repeated_station_in_static_route", FLAG, MASK, "Station code has more than one candidate visit in the static schedule."),
    col("repeated_station_visit_distinct", FLAG, MASK, "Repeated observed station visits assigned different reliable schedule rows."),
    col("schedule_visit_reused", FLAG, MASK, "Unique clock matching assigned one static visit to multiple observed rows."),
    col("matched_route_order_conflict", FLAG, MASK, "The uniquely matched static route has inconsistent serial/file order."),
    col("incoming_route_order_conflict", FLAG, MASK, "Comparable consecutive schedule serials are nonincreasing."),
    col("valid_route_alignment", FLAG, MASK, "Unique and unreused visit on a reliable route with no neighboring order conflict."),
    col("matched_static_schedule_constant_clock", FLAG, MASK, "Matched route uses one common clock across a multistop timetable."),
    col("date_key_semantics_unverified", FLAG, MASK, "The source has no independently verified event-date interpretation."),
    col("candidate_timezone_unverified", FLAG, MASK, "The source does not verify the assumed local-time basis."),
    col("candidate_event_day_ambiguous", FLAG, MASK, "The origin date interpretation and actual absolute event day are unverified."),
    col("candidate_midnight_rollover", FLAG, MASK, "Dated scheduled clocks enter a later day at this observation."),
    col("candidate_multiday_run", FLAG, MASK, "Dated scheduled departure reaches day two or later in this run."),
    col("valid_candidate_schedule_timestamps", FLAG, MASK, "Date key is parseable and the two valid aligned schedule bases agree."),
    col("valid_candidate_timestamps", FLAG, MASK, "Both candidate actual timestamps and their schedule times are present."),
    col("previous_source_row_for_candidate_gap", N64, AUDIT, "Preceding original observation row used for the candidate gap.", True),
    col("candidate_cross_stop_gap_minutes", N32, AUDIT, "Current candidate arrival minus preceding candidate departure.", True),
    col("candidate_cross_stop_inversion", FLAG, MASK, "An assessed incoming candidate gap is negative."),
    col("positive_to_zero_candidate_inversion", FLAG, MASK, "Inversion after a positive reported departure and before a zero arrival label."),
    col("candidate_zero_time_positive_distance", FLAG, MASK, "An assessed zero gap on a positive-distance adjacent static route segment."),
    col("candidate_within_stop_inversion", FLAG, MASK, "Candidate departure precedes candidate arrival at this row."),
    col("candidate_chronology_consistent", FLAG, MASK, "No inversion or zero-minute positive-distance conflict in assessed neighboring pairs or own visit. Null when unassessed.", True),
    col("independent_departure_provenance", FLAG, MASK, "Independent attribution for the departure event. False for this release."),
    col("observation_availability_verified", FLAG, MASK, "Evidence of time of observation availability. False for this release."),
    col("retrospective_reported_arrival_eligible", FLAG, MASK, "Well-identified mapped row with a reported arrival label and no exact duplicate."),
    col("retrospective_reported_departure_eligible", FLAG, MASK, "Well-identified mapped row with a reported departure label and no exact duplicate."),
    col("retrospective_arrival_timing_eligible", FLAG, MASK, "Reported-arrival mask plus aligned candidate arrival and assessed consistent chronology."),
    col("strict_historical_forecasting_eligible", FLAG, MASK, "Verified forecast-time availability. False for this release."),
    col("retrospective_timing_first_exclusion", TEXT, AUDIT, "Mutually exclusive first reason or eligible for retrospective arrival timing."),
))

SCHEMAS = {
    "train_observations": schema(observations),
    "train_schedules": schema([
        col("source_row_number", N64, IDENTIFIER, "One-based logical static schedule row after header."),
        col("train_number", TEXT, IDENTIFIER, "Original train identifier.", True),
        col("train_name", TEXT, STATIC, "Original train name.", True),
        col("station_code", TEXT, IDENTIFIER, "Original station code.", True),
        col("station_name", TEXT, STATIC, "Original station name.", True),
        col("route_serial_raw", TEXT, SCHEDULE, "Original route serial token.", True),
        col("route_serial", N32, SCHEDULE, "Integer interpretation of original serial.", True),
        col("route_file_order", N32, SCHEDULE, "One-based order within the train in the source schedule."),
        col("route_serial_order", N32, SCHEDULE, "Rank by positive unique original serial when the route supports it.", True),
        col("station_occurrence_in_file_order", N32, SCHEDULE, "Station occurrence on the train in schedule file order.", True),
        col("station_occurrence_by_route_serial", N32, SCHEDULE, "Station occurrence on the train by unique route serial rank.", True),
        col("distance_from_origin_raw", TEXT, SCHEDULE, "Original cumulative distance token.", True),
        col("distance_from_origin_km", N32, SCHEDULE, "Parsed cumulative distance in released kilometres.", True),
        col("scheduled_arrival_clock_raw", TEXT, SCHEDULE, "Original static scheduled arrival clock text.", True),
        col("scheduled_departure_clock_raw", TEXT, SCHEDULE, "Original static scheduled departure clock text.", True),
        col("scheduled_arrival_clock_minute", N16, SCHEDULE, "Static arrival clock minute of day.", True),
        col("scheduled_departure_clock_minute", N16, SCHEDULE, "Static departure clock minute of day.", True),
        col("candidate_arrival_offset_minutes", N32, CANDIDATE, "Minimum nondecreasing arrival offset on a reliable static route.", True),
        col("candidate_departure_offset_minutes", N32, CANDIDATE, "Minimum nondecreasing departure offset on a reliable static route.", True),
        col("record_width_valid", FLAG, MASK, "Schedule record has the expected eight fields."),
        col("valid_train_identifier", FLAG, MASK, "Identifier contains exactly five ASCII digits."),
        col("valid_station_identifier", FLAG, MASK, "Identifier contains uppercase ASCII letters or digits."),
        col("station_mapped", FLAG, MASK, "Schedule station occurs in the released zone mapping."),
        col("duplicate_route_serial", FLAG, MASK, "Positive route serial occurs more than once on the train."),
        col("route_order_conflict", FLAG, MASK, "Route file order is not the contiguous released serial sequence from one."),
        col("constant_clock_multistop_route", FLAG, MASK, "A multistop route has one constant scheduled clock."),
        col("repeated_station_in_route", FLAG, MASK, "Station appears more than once on the scheduled train."),
        col("raw_csv_fields_if_bad_width", pa.list_(pa.field("element", TEXT)), AUDIT, "Exact fields when record width is invalid.", True),
    ]),
    "station_metadata": schema([
        col("source_entry_number", N32, IDENTIFIER, "One-based insertion order in the verified source station map."),
        col("station_code", TEXT, IDENTIFIER, "Original mapped station code."),
        col("station_zone", TEXT, STATIC, "Original station-to-zone mapping."),
        col("valid_station_identifier", FLAG, MASK, "Identifier contains uppercase ASCII letters or digits."),
        col("valid_zone_token", FLAG, MASK, "Zone code contains uppercase ASCII letters."),
        col("released_component_id", TEXT, AUDIT, "Lexically first mapped station of the released undirected component."),
        col("released_component_size", N32, AUDIT, "Number of mapped stations in the component."),
    ]),
    "railway_topology": schema([
        col("source_row_number", N64, IDENTIFIER, "One-based logical source topology row after header."),
        col("from_station_code", TEXT, IDENTIFIER, "Released first endpoint. Field order conveys no verified direction.", True),
        col("to_station_code", TEXT, IDENTIFIER, "Released second endpoint. Field order conveys no verified direction.", True),
        col("distance_raw", TEXT, STATIC, "Original edge distance token.", True),
        col("distance_km", N32, STATIC, "Released edge distance in kilometres, including nonpositive values.", True),
        col("ntrains_raw", TEXT, STATIC, "Original ntrains token.", True),
        col("ntrains", N32, STATIC, "Released schedule passage count, including repeated passages.", True),
        col("record_width_valid", FLAG, MASK, "Topology record has the expected four fields."),
        col("valid_station_identifiers", FLAG, MASK, "Both endpoint identifiers pass the station syntax check."),
        col("mapped_endpoints", FLAG, MASK, "Both endpoints occur in the released station map."),
        col("valid_topology_distance", FLAG, MASK, "The parsed distance is positive."),
        col("valid_reported_passage_count", FLAG, MASK, "The parsed ntrains value is nonnegative."),
        col("undirected_duplicate_edge", FLAG, MASK, "This unordered endpoint pair occurs more than once in the release."),
        col("self_edge", FLAG, MASK, "Both released endpoints designate the same station."),
        col("released_connectivity_eligible", FLAG, MASK, "The edge has two mapped, valid, distinct endpoints independently of distance."),
        col("schedule_file_order_passages", N32, AUDIT, "Independent count of adjacent unordered stop pairs in schedule file order.", True),
        col("ntrains_matches_schedule_passages", FLAG, MASK, "The true release count equals the independently counted schedule passages."),
        col("released_component_id", TEXT, AUDIT, "Component ID using released connectivity regardless of distance.", True),
        col("raw_csv_fields_if_bad_width", pa.list_(pa.field("element", TEXT)), AUDIT, "Exact fields when record width is invalid.", True),
    ]),
}


def describe_schema(table_schema):
    forecast_input_columns(table_schema)
    return [{"name": field.name, "type": str(field.type), "nullable": field.nullable,
             "role": field.metadata[b"role"].decode(), "definition": field.metadata[b"definition"].decode(),
             "forecast_input": False} for field in table_schema]
