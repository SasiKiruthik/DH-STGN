from dataclasses import dataclass
from datetime import datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data_preparation.preprocessing import publish_stage, write_parquet
from src.data_preparation.preprocessing_validation import validate_table
from src.data_preparation.quality_validation import observation_records, topology_records
from src.data_preparation.route_alignment import schedule_records
from src.data_preparation.schema_validation import SCHEMAS, forecast_input_columns
from src.data_preparation.source_loader import observation_groups
from src.data_preparation.temporal_processing import candidate_actual, clock_difference, scheduled_offsets


TRAIN = "00961"
RELEASE = "example"
ZONES = {"NAN": "A", "B": "A", "C": "B", "D": "B", "E": "C"}


@dataclass
class TestSource:
    __test__ = False
    rows: tuple
    spec = {"sha256": "a" * 64}

    def records(self):
        return enumerate(self.rows, 1)


def route(*stops):
    return TestSource(tuple(
        (str(serial), TRAIN, "Example", station, station, str(index * 10), arrival, departure)
        for index, (serial, station, arrival, departure) in enumerate(stops)
    ))


def observed(station, schedule_arrival, schedule_departure, actual_arrival=None, actual_departure=None,
             arrival_label="0.0", departure_label="0.0", date_key="2024-09-30"):
    return (TRAIN, date_key, station, schedule_arrival,
            schedule_arrival if actual_arrival is None else actual_arrival, arrival_label,
            schedule_departure, schedule_departure if actual_departure is None else actual_departure, departure_label)


def materialize(schedule, *observations):
    visits, lookup, _ = schedule_records(schedule, ZONES)
    return visits, list(observation_records(TestSource(observations), RELEASE, ZONES, lookup))


def test_midnight_multiday_keeps_date_key_and_records_only_candidate_time():
    schedule = route(
        (1, "NAN", "11:55 PM", "11:58 PM"),
        (2, "B", "12:03 AM", "12:05 AM"),
        (3, "C", "11:55 PM", "11:59 PM"),
        (4, "D", "12:08 AM", "12:10 AM"),
    )
    _, rows = materialize(schedule, *(observed(stop[3], stop[6], stop[7]) for stop in schedule.rows))
    assert [row["dated_scheduled_arrival_offset_minutes"] for row in rows] == [1435, 1443, 2875, 2888]
    assert [row["candidate_midnight_rollover"] for row in rows] == [False, True, False, True]
    assert rows[-1]["candidate_reported_actual_arrival"] == datetime(2024, 10, 2, 0, 8)
    assert all(row["candidate_multiday_run"] and row["date_key_raw"] == "2024-09-30" for row in rows)
    assert all(row["candidate_event_day_ambiguous"] and row["candidate_timezone_unverified"] for row in rows)
    assert all(row["verified_actual_arrival_timestamp"] is None and row["arrival_observation_available_at"] is None for row in rows)
    assert not any(row["strict_historical_forecasting_eligible"] for row in rows)


def test_schedule_rollover_within_stop_and_missing_clock_stops_chain():
    assert list(scheduled_offsets([(1439, 2), (15, None), (20, 22)])) == [(1439, 1442), (None, None), (None, None)]


def test_signed_delay_and_whole_days_remain_original():
    schedule = route(
        (1, "NAN", "12:01 AM", "12:01 AM"),
        (2, "B", "12:30 AM", "12:35 AM"),
    )
    _, rows = materialize(schedule,
        observed("NAN", "12:01 AM", "12:01 AM", "11:59 PM", "11:59 PM", "-2.0", "-2"),
        observed("B", "12:30 AM", "12:35 AM", "12:31 AM", "12:36 AM", "1441", "1441"),
    )
    early, extreme = rows
    assert early["train_number"] == TRAIN and early["station_code"] == "NAN" and early["station_mapped"]
    assert early["arrival_delay_raw"] == "-2.0" and early["arrival_delay_minutes"] == -2
    assert early["arrival_clock_difference_minutes"] == 1438
    assert early["candidate_reported_actual_arrival"] == datetime(2024, 9, 29, 23, 59)
    assert extreme["arrival_delay_minutes"] == extreme["departure_delay_minutes"] == 1441
    assert extreme["arrival_whole_delay_days_unverified"] and extreme["valid_reported_departure_label"]
    assert extreme["candidate_reported_actual_arrival"] is None
    assert not extreme["independent_departure_provenance"]


def test_zero_missing_malformed_and_one_minute_are_distinct():
    schedule = route((1, "NAN", "10:00 AM", "10:01 AM"), (2, "B", "10:10 AM", "10:11 AM"))
    _, rows = materialize(schedule,
        observed("NAN", "10:00 AM", "10:01 AM", "10:01 AM", "10:01 AM", "0.0", ""),
        observed("B", "10:10 AM", "10:11 AM", "13:03 AM", "10:11 AM", "0.1", "0"),
    )
    first, second = rows
    assert first["arrival_delay_minutes"] == 0 and first["valid_reported_arrival_label"]
    assert first["arrival_zero_label_clock_plus_one"] and first["candidate_reported_actual_arrival"] is None
    assert first["departure_label_missing"] and first["departure_delay_minutes"] is None
    assert not first["departure_label_malformed"]
    assert second["arrival_label_malformed"] and second["reported_actual_arrival_clock_malformed"]
    assert not second["arrival_label_missing"] and second["arrival_delay_minutes"] is None
    assert second["departure_delay_minutes"] == 0 and second["valid_candidate_departure_timestamp"]


def test_withheld_candidate_time_never_repairs_cross_stop_inversion():
    schedule = route((1, "NAN", "10:00 AM", "10:00 AM"), (2, "B", "10:10 AM", "10:11 AM"))
    _, rows = materialize(schedule,
        observed("NAN", "10:00 AM", "10:00 AM", "10:30 AM", "10:30 AM", "30", "30"),
        observed("B", "10:10 AM", "10:11 AM"),
    )
    first, second = rows
    assert second["candidate_reported_actual_arrival"] == datetime(2024, 9, 30, 10, 10)
    assert second["candidate_cross_stop_gap_minutes"] == -20
    assert second["previous_source_row_for_candidate_gap"] == first["source_row_number"]
    assert second["candidate_cross_stop_inversion"] and second["positive_to_zero_candidate_inversion"]
    assert not any(row["candidate_chronology_consistent"] or row["retrospective_arrival_timing_eligible"] for row in rows)
    assert all(row["retrospective_reported_arrival_eligible"] for row in rows)


def test_repeated_visits_are_distinct_when_clocks_identify_each():
    schedule = route((1, "NAN", "08:00 AM", "08:00 AM"), (2, "B", "09:00 AM", "09:01 AM"),
                     (3, "NAN", "10:00 AM", "10:00 AM"))
    _, rows = materialize(schedule, *(observed(stop[3], stop[6], stop[7]) for stop in schedule.rows))
    repeated = [rows[0], rows[2]]
    assert [row["observed_station_occurrence"] for row in repeated] == [1, 2]
    assert [row["matched_schedule_station_occurrence"] for row in repeated] == [1, 2]
    assert [row["schedule_clock_candidate_rows"] for row in repeated] == [[1], [3]]
    assert all(row["repeated_station_visit_distinct"] and not row["exact_duplicate_record"] for row in repeated)


def test_ambiguous_visit_preserves_candidates_and_duplicate_group():
    schedule = route((1, "NAN", "08:00 AM", "08:00 AM"), (2, "B", "09:00 AM", "09:01 AM"),
                     (3, "NAN", "08:00 AM", "08:00 AM"))
    row = observed("NAN", "08:00 AM", "08:00 AM")
    _, rows = materialize(schedule, row, row)
    assert all(item["route_alignment_status"] == "ambiguous_visit" for item in rows)
    assert all(item["schedule_clock_candidate_rows"] == [1, 3] and item["exact_duplicate_record"] for item in rows)
    assert [item["duplicate_excess_record"] for item in rows] == [False, True]
    assert len({item["source_row_id"] for item in rows}) == 2
    assert not any(item["valid_route_alignment"] or item["repeated_station_visit_distinct"] for item in rows)


def test_route_order_conflict_and_unmapped_observation_preserve_raw_data():
    schedule = route((1, "NAN", "08:00 AM", "08:00 AM"), (4, "B", "09:00 AM", "09:01 AM"),
                     (4, "C", "10:00 AM", "10:00 AM"))
    visits, rows = materialize(schedule, observed("B", "09:00 AM", "09:01 AM"), observed("TMA", "09:30 AM", "09:31 AM"))
    assert visits[1]["route_file_order"] == 2 and visits[1]["route_serial"] == 4
    assert visits[1]["route_serial_order"] is None and visits[1]["duplicate_route_serial"]
    assert rows[0]["matched_route_order_conflict"] and not rows[0]["valid_candidate_schedule_timestamps"]
    assert rows[1]["station_code"] == "TMA" and rows[1]["station_zone"] is None
    assert rows[1]["route_alignment_status"] == "station_absent_from_train"


def test_malformed_width_and_date_stay_recoverable():
    schedule = route((1, "NAN", "08:00 AM", "08:00 AM"))
    record = observed("NAN", "08:00 AM", "08:00 AM", date_key="2024-02-30") + ("extra field",)
    _, rows = materialize(schedule, record)
    row = rows[0]
    assert not row["record_width_valid"] and row["raw_csv_fields_if_bad_width"] == list(record)
    assert row["date_key_malformed"] and row["date_key"] is None and row["date_key_raw"] == record[1]
    assert row["retrospective_timing_first_exclusion"] == "invalid_record_width"


def test_noncontiguous_group_raises_before_incomplete_duplicate_audit():
    first = observed("NAN", "08:00 AM", "08:00 AM")
    second = observed("B", "08:00 AM", "08:00 AM", date_key="2024-09-29")
    with pytest.raises(ValueError, match="Noncontiguous"):
        list(observation_groups(TestSource((first, second, first))))


def test_topology_distance_mask_is_independent_of_connectivity():
    schedule = route((1, "NAN", "08:00 AM", "08:00 AM"), (2, "B", "09:00 AM", "09:01 AM"),
                     (3, "NAN", "10:00 AM", "10:00 AM"), (4, "C", "11:00 AM", "11:01 AM"))
    _, _, passages = schedule_records(schedule, ZONES)
    source = TestSource((("B", "NAN", "0", "2"), ("NAN", "C", "-1", "1")))
    edges, stations, stats = topology_records(source, ZONES, passages)
    assert [(row["from_station_code"], row["to_station_code"]) for row in edges] == [("B", "NAN"), ("NAN", "C")]
    assert [row["distance_km"] for row in edges] == [0, -1]
    assert all(row["released_connectivity_eligible"] and row["ntrains_matches_schedule_passages"] for row in edges)
    assert not any(row["valid_topology_distance"] for row in edges)
    assert [row["released_component_size"] for row in stations] == [3, 3, 3, 1, 1]
    assert stats["schedule_pairs_absent_from_topology"] == 0


def test_future_perturbation_changes_audit_only_and_no_forecast_inputs_are_exposed():
    schedule = route((1, "NAN", "10:00 AM", "10:00 AM"), (2, "B", "10:10 AM", "10:10 AM"))
    early = observed("NAN", "10:00 AM", "10:00 AM", "10:20 AM", "10:20 AM", "20", "20")
    future = observed("B", "10:10 AM", "10:10 AM")
    future_changed = observed("B", "10:10 AM", "10:10 AM", "10:30 AM", "10:30 AM", "20", "20")
    _, before = materialize(schedule, early, future)
    _, after = materialize(schedule, early, future_changed)
    assert before[0]["candidate_chronology_consistent"] is False and after[0]["candidate_chronology_consistent"] is True
    assert before[0]["arrival_delay_raw"] == after[0]["arrival_delay_raw"] == "20"
    for schema in SCHEMAS.values():
        assert forecast_input_columns(schema) == ()
    schema = SCHEMAS["train_observations"]
    first = schema.field(0).with_metadata({"role": "identifier", "forecast_input": "true"})
    with pytest.raises(ValueError, match="forecast input"):
        forecast_input_columns(schema.set(0, first))


def test_readback_reconciles_and_rejects_original_label_changes(tmp_path):
    schedule = route((1, "NAN", "11:58 PM", "11:58 PM"))
    raw = observed("NAN", "11:58 PM", "11:58 PM", "12:01 AM", "12:01 AM", "3.0", "3")
    _, rows = materialize(schedule, raw)
    path = tmp_path / "train_observations.parquet"
    schema = SCHEMAS["train_observations"]
    write_parquet(path, rows, schema, 1, "zstd")
    result, _ = validate_table(path, "train_observations", {"observations": TestSource((raw,))}, RELEASE)
    assert result["reconciliation"]["matching_derived_rows"] == 1
    assert result["observations"]["reported_labels"]["arrival"]["histogram_minutes"] == {"3": 1}
    rows[0]["departure_delay_minutes"] = 4
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
    with pytest.raises(ValueError, match="differs from source in departure_delay_minutes"):
        validate_table(path, "train_observations", {"observations": TestSource((raw,))}, RELEASE)


def test_candidate_actual_rejects_missing_and_unverified_whole_days():
    scheduled = datetime(2024, 9, 30, 10)
    assert clock_difference(600, 601, None) == (1, 1, None)
    assert candidate_actual(scheduled, 1440, 0) is None
    assert candidate_actual(scheduled, None, None) is None


def test_staged_publication_rejects_unexpected_existing_directory(tmp_path):
    stage = tmp_path / ".rstgcn_v1-stage-example"
    stage.mkdir()
    destination = tmp_path / "rstgcn_v1"
    destination.mkdir()
    sentinel = destination / "existing.txt"
    sentinel.write_text("existing data", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected existing output inventory"):
        publish_stage(stage, destination, {})
    assert stage.is_dir() and sentinel.read_text(encoding="utf-8") == "existing data"
