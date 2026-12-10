"""Independently reconcile staged Parquet with raw inputs and fingerprint logical values."""

import hashlib
from collections import Counter
from decimal import Decimal
from functools import lru_cache
from itertools import islice

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .quality_validation import observation_id_prefix
from .schema_validation import MASK, RAW_OBSERVATION_COLUMNS, SCHEMAS, describe_schema
from .source_loader import pad_fields, sha256_file


FINGERPRINT_BATCH_ROWS = 16384
SOURCE_COLUMNS = {
    "train_observations": RAW_OBSERVATION_COLUMNS,
    "train_schedules": (
        "route_serial_raw", "train_number", "train_name", "station_code", "station_name",
        "distance_from_origin_raw", "scheduled_arrival_clock_raw", "scheduled_departure_clock_raw",
    ),
    "railway_topology": ("from_station_code", "to_station_code", "distance_raw", "ntrains_raw"),
    "station_metadata": ("station_code", "station_zone"),
}
SOURCE_ROLES = {
    "train_observations": "observations",
    "train_schedules": "schedule",
    "railway_topology": "topology",
    "station_metadata": "station_zones",
}
VALUE_COUNTS = {
    "train_observations": (
        "route_alignment_status", "retrospective_timing_first_exclusion", "arrival_delay_minutes",
        "departure_delay_minutes", "schedule_bases_agree", "candidate_chronology_consistent",
    ),
    "station_metadata": ("station_zone",),
    "railway_topology": ("distance_km",),
}


def ensure_equal(actual, expected, context):
    if actual != expected:
        raise ValueError(f"{context}: got {actual!r}, expected {expected!r}")


@lru_cache(maxsize=8192)
def exact_release_delay(raw):
    """Independently read the exact numeric value of each label in this pinned release."""
    value = Decimal(raw)
    if value != value.to_integral_value():
        raise ValueError(f"Nonintegral label in pinned release: {raw!r}")
    return int(value)


def verify_array(batch, name, values, path, first):
    actual = batch.column(name)
    if not actual.equals(pa.array(values, type=actual.type)):
        raise ValueError(f"{path.name} differs from source in {name}, rows {first}–{first + len(actual) - 1}")


def reconcile_batch(batch, records, name, source, release_id, path, first):
    columns = SOURCE_COLUMNS[name]
    width = len(columns)
    ordinals, fields = zip(*records, strict=True)
    values = [pad_fields(row, width) for row in fields]
    ordinal_column = "source_entry_number" if name == "station_metadata" else "source_row_number"
    verify_array(batch, ordinal_column, ordinals, path, first)
    for column, tokens in zip(columns, zip(*values, strict=True), strict=True):
        verify_array(batch, column, tokens, path, first)
    if name != "station_metadata":
        verify_array(batch, "raw_csv_fields_if_bad_width",
                     [None if len(row) == width else list(row) for row in fields], path, first)
    if name == "train_observations":
        prefix = observation_id_prefix(release_id, source)
        verify_array(batch, "source_row_id", [f"{prefix}{ordinal}" for ordinal in ordinals], path, first)
        for index, event in ((5, "arrival"), (8, "departure")):
            verify_array(batch, f"{event}_delay_minutes", [exact_release_delay(row[index]) for row in values], path, first)
    if name == "railway_topology":
        for index, field in ((2, "distance_km"), (3, "ntrains")):
            verify_array(batch, field, [int(row[index]) for row in values], path, first)


def value_counts(array):
    return {row["values"]: row["counts"] for row in pc.value_counts(array).to_pylist()}


def true_count(array):
    return pc.sum(array).as_py() or 0


def add_counts(counts, batch, mask_columns):
    for name in mask_columns:
        array = batch.column(name)
        true = true_count(array)
        counts[name].update(true=true, false=len(array) - array.null_count - true, null=array.null_count)


def distribution(counts, total):
    return {name: {"rows": count, "percent": round(100 * count / total, 6) if total else 0.0}
            for name, count in counts.items()}


def json_counts(counts):
    return {("null" if key is None else str(key).lower() if isinstance(key, bool) else str(key)): count
            for key, count in counts.items()}


def summarize_observations(batch, stats):
    trains, dates, stations = (batch.column(name) for name in ("train_number", "date_key_raw", "station_code"))
    stats["trains"].update(pc.unique(trains).to_pylist())
    stats["date_keys"].update(pc.unique(dates).to_pylist())
    stats["stations"].update(pc.unique(stations).to_pylist())
    stats["unmapped"].update(value_counts(pc.filter(stations, pc.invert(batch.column("station_mapped")))))
    counts = stats["counters"]
    counts["train_date_groups"] += true_count(pc.equal(batch.column("run_source_position"), 1))
    counts["literal_nan_observations"] += true_count(pc.equal(stations, "NAN"))
    counts["leading_zero_observations"] += true_count(pc.starts_with(trains, "0"))
    counts["both_reported_labels_equal"] += true_count(
        pc.equal(batch.column("arrival_delay_minutes"), batch.column("departure_delay_minutes"))
    )
    gap = batch.column("candidate_cross_stop_gap_minutes")
    counts["cross_stop_pairs_total"] += batch.num_rows - true_count(pc.equal(batch.column("run_source_position"), 1))
    counts["cross_stop_pairs_testable"] += batch.num_rows - gap.null_count
    counts["cross_stop_pairs_zero_gap"] += true_count(pc.equal(gap, 0))
    counts["cross_stop_pairs_positive_gap"] += true_count(pc.greater(gap, 0))
    counts["candidate_dwell_testable"] += true_count(batch.column("valid_candidate_timestamps"))

    checks = {
        "invalid_record_width": pc.invert(batch.column("record_width_valid")),
        "invalid_train_identifier": pc.invert(batch.column("valid_train_identifier")),
        "invalid_station_identifier": pc.invert(batch.column("valid_station_identifier")),
        "invalid_source_date_key": pc.is_null(batch.column("date_key")),
        "unmapped_station": pc.invert(batch.column("station_mapped")),
        "exact_duplicate": batch.column("exact_duplicate_record"),
        "invalid_reported_arrival_label": pc.invert(batch.column("valid_reported_arrival_label")),
        "nonunique_or_unmatched_visit": pc.not_equal(batch.column("route_alignment_status"), "matched"),
        "route_alignment_invalid": pc.invert(batch.column("valid_route_alignment")),
        "unsupported_schedule_time": pc.invert(batch.column("valid_candidate_schedule_timestamps")),
        "unverified_whole_arrival_delay_days": batch.column("arrival_whole_delay_days_unverified"),
        "arrival_clock_label_disagrees": batch.column("arrival_clock_label_disagrees"),
        "unsupported_actual_arrival_time": pc.invert(batch.column("valid_candidate_arrival_timestamp")),
        "chronology_unassessed": pc.is_null(batch.column("candidate_chronology_consistent")),
        "candidate_chronology_conflict": pc.equal(batch.column("candidate_chronology_consistent"), False),
    }
    stats["overlapping"].update({key: true_count(array) for key, array in checks.items()})
    for key in ("candidate_scheduled_arrival", "candidate_scheduled_departure",
                "candidate_reported_actual_arrival", "candidate_reported_actual_departure",
                "candidate_cross_stop_gap_minutes"):
        array = batch.column(key)
        bounds = pc.min_max(array).as_py()
        if bounds["min"] is not None:
            prior = stats["ranges"].get(key, bounds)
            stats["ranges"][key] = {"min": min(bounds["min"], prior["min"]), "max": max(bounds["max"], prior["max"])}


def initial_observation_stats():
    return {"trains": set(), "date_keys": set(), "stations": set(), "unmapped": Counter(),
            "counters": Counter(), "overlapping": Counter(), "ranges": {}}


def finish_observation_stats(stats, rows, frequencies):
    trains, stations, date_keys = (stats[key] for key in ("trains", "stations", "date_keys"))
    result = dict(stats["counters"])
    result.update(
        train_identifiers=len(trains - {None, ""}),
        train_identifiers_with_leading_zero=sum(train.startswith("0") for train in trains - {None, ""}),
        observation_station_identifiers=len(stations - {None, ""}),
        mapped_observation_station_identifiers=len(stations - stats["unmapped"].keys() - {None, ""}),
        unmapped_observation_stations=json_counts(stats["unmapped"]),
        source_date_keys=sorted(date_keys - {None, ""}),
    )
    result["timing_exclusions_overlapping"] = distribution(stats["overlapping"], rows)
    result["timing_exclusions_first_reason"] = distribution(frequencies["retrospective_timing_first_exclusion"], rows)
    result["route_alignment_status"] = distribution(frequencies["route_alignment_status"], rows)
    result["ranges"] = stats["ranges"]
    result["reported_labels"] = {}
    for event in ("arrival", "departure"):
        counts = frequencies[f"{event}_delay_minutes"]
        valid = [value for value in counts if value is not None]
        result["reported_labels"][event] = {
            "min_minutes": min(valid), "max_minutes": max(valid), "zero": counts[0],
            "negative": sum(counts[value] for value in valid if value < 0),
            "at_least_24h": sum(counts[value] for value in valid if value >= 1440),
            "null": counts[None], "histogram_minutes": json_counts(counts),
        }
    return result


def validate_table(path, name, sources, release_id):
    """Scan deserialized rows in fixed batches; the hash excludes writer/runtime metadata."""
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    if not schema.equals(SCHEMAS[name], check_metadata=True):
        raise ValueError(f"Unexpected read-back schema for {path.name}")
    source = sources[SOURCE_ROLES[name]]
    records = (enumerate(source.station_zones().items(), 1) if name == "station_metadata" else source.records())
    digest = hashlib.sha256()
    digest.update(schema.serialize())
    fields = describe_schema(schema)
    mask_counts = {field["name"]: Counter(true=0, false=0, null=0) for field in fields if field["role"] == MASK}
    frequencies = {column: Counter() for column in VALUE_COUNTS.get(name, ())}
    null_counts = Counter({field.name: 0 for field in schema})
    observations = initial_observation_stats() if name == "train_observations" else None
    components = {}
    rows = 0
    for batch in parquet.iter_batches(batch_size=FINGERPRINT_BATCH_ROWS):
        expected = list(islice(records, batch.num_rows))
        ensure_equal(len(expected), batch.num_rows, f"{name} source rows corresponding to next batch")
        reconcile_batch(batch, expected, name, source, release_id, path, rows + 1)
        digest.update(batch.serialize())
        rows += batch.num_rows
        add_counts(mask_counts, batch, mask_counts)
        for field, column in zip(schema, batch.columns, strict=True):
            null_counts[field.name] += column.null_count
        for column, counts in frequencies.items():
            counts.update(value_counts(batch.column(column)))
        if observations is not None:
            summarize_observations(batch, observations)
        if name == "station_metadata":
            for component, size in zip(batch.column("released_component_id").to_pylist(),
                                       batch.column("released_component_size").to_pylist(), strict=True):
                ensure_equal(components.setdefault(component, size), size, f"Component {component} size")
    if next(records, None) is not None:
        raise ValueError(f"{name} Parquet ended before its verified raw source")
    ensure_equal(rows, parquet.metadata.num_rows, f"{name} footer count")
    result = {
        "rows": rows, "logical_sha256": digest.hexdigest(), "schema": fields,
        "column_null_counts": dict(null_counts),
        "mask_distributions": {key: distribution(counts, rows) for key, counts in mask_counts.items()},
        "reconciliation": {"raw_rows": rows, "matching_derived_rows": rows, "mismatches": 0,
                           "matched_original_fields": list(SOURCE_COLUMNS[name])},
        "value_counts": {key: json_counts(counts) for key, counts in frequencies.items()
                         if key not in ("arrival_delay_minutes", "departure_delay_minutes")},
    }
    if observations is not None:
        result["reconciliation"]["also_checked"] = ["source_row_number", "source_row_id",
                                                    "arrival_delay_minutes", "departure_delay_minutes"]
        result["observations"] = finish_observation_stats(observations, rows, frequencies)
    if components:
        result["released_component_sizes"] = components
    return result, {"bytes": path.stat().st_size, "file_sha256": sha256_file(path)}
