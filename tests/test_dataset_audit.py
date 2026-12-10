import io

import pytest

from scripts import audit_dataset as base
from scripts import investigate_dataset as audit


def event_row(station, scheduled_arrival="09:10 AM", actual_arrival="09:20 AM", arrival_delay="10.0",
              scheduled_departure="09:12 AM", actual_departure="09:22 AM", departure_delay="10.0"):
    return ("00961", "2024-09-01", station, scheduled_arrival, actual_arrival, arrival_delay,
            scheduled_departure, actual_departure, departure_delay)


def stop(serial, station, arrival, departure, offset=0):
    return base.Stop(serial, station, serial * 10, arrival, departure, arrival + offset, departure + offset)


def test_midnight_rollover_retains_service_key():
    before = audit.inspect_event(event_row("AAA", "11:58 PM", "11:58 PM", "0.0", "11:59 PM", "11:59 PM", "0.0"))
    after = audit.inspect_event(event_row("BBB", "12:02 AM", "12:02 AM", "0.0", "12:04 AM", "12:04 AM", "0.0"),
                                previous_dated_departure=before.dated_departure)
    assert (after.dated_arrival, after.dated_departure) == (1442, 1444)
    assert after.raw[1] == before.raw[1] == "2024-09-01"


def test_multi_day_journey_preserves_multiple_rollovers():
    candidates = []
    previous = None
    for clock in (1430, 10, 1420, 20, 1410, 30):
        previous = audit.unwrap_clock(clock, previous)
        candidates.append(previous)
    assert candidates == [1430, 1450, 2860, 2900, 4290, 4350]


def test_repeated_station_visits_require_a_unique_clock_pair():
    early = stop(2, "AAA", 550, 552)
    later = stop(8, "AAA", 650, 652)
    same_clock_next_day = stop(9, "AAA", 550, 552, 1440)
    assert audit.select_visit([early, later], 650, 652) == (later, "matched")
    assert audit.select_visit([early, same_clock_next_day], 550, 552) == (None, "ambiguous_visit")


def test_duplicate_route_serial_keeps_both_station_codes():
    first = stop(29, "CHKE", 137, 140)
    second = stop(29, "GNR", 421, 423)
    assert audit.serial_collisions([first, second]) == {29: ["CHKE", "GNR"]}


def test_leading_zero_train_number_is_preserved_by_reader(tmp_path):
    path = tmp_path / "observations.csv"
    path.write_text(base.OBSERVATIONS + "\n" + ",".join(event_row("AAA")) + "\n", encoding="utf-8")
    with base.csv_rows(path, base.OBSERVATIONS) as reader:
        row = tuple(next(reader))
    assert audit.inspect_event(row).raw[0] == "00961"
    assert base.TRAIN_CODE.fullmatch(row[0])


def test_literal_nan_station_is_a_valid_join_key():
    station = stop(1, "NAN", 550, 552)
    event = audit.inspect_event(event_row("NAN"), [station])
    assert event.raw[2] == "NAN"
    assert event.visit is station
    assert base.STATION_CODE.fullmatch(event.raw[2])


def test_zero_delay_one_minute_discrepancy_is_visible():
    event = audit.inspect_event(event_row("NAN", actual_arrival="09:11 AM", arrival_delay="0.0",
                                          actual_departure="09:13 AM", departure_delay="0.0"))
    assert event.arrival_delay == event.departure_delay == 0
    assert event.arrival_residual == event.departure_residual == 1


def test_delay_longer_than_a_day_remains_intact():
    event = audit.inspect_event(event_row("AAA", arrival_delay="1450.0", departure_delay="1450.0"))
    assert event.arrival_delay == 1450
    assert event.dated_arrival + event.arrival_delay == 2000
    assert event.arrival_residual == 0
    assert audit.nested_delay("24H 10M") == 1450
    assert audit.nested_delay("24H") == 1440
    assert audit.nested_delay("") is None


def test_impossible_consecutive_timestamps_keep_negative_gap():
    previous = audit.inspect_event(event_row("AAA", actual_arrival="10:00 AM", arrival_delay="50.0",
                                             actual_departure="10:02 AM", departure_delay="50.0"),
                                   [stop(1, "AAA", 550, 552)])
    current = audit.inspect_event(event_row("BBB", "09:30 AM", "09:30 AM", "0.0", "09:32 AM", "09:32 AM", "0.0"),
                                  [stop(2, "BBB", 570, 572)], previous.dated_departure)
    assert audit.assess_pair(previous, current) == (-32, -32, None)
    assert audit.inversion_pattern(previous, current, -32) == "positive_delay_to_recorded_zero"


@pytest.mark.parametrize(("delay", "expected"), [("10.00", True), ("11.0", False)])
def test_identical_arrival_and_departure_labels_are_measured(delay, expected):
    assert audit.departure_equal(audit.inspect_event(event_row("AAA", departure_delay=delay))) is expected


def test_streamed_nested_record_preserves_train_date_station_keys():
    stream = io.StringIO('{"00961":{"01-09-2024":{"NAN":["01M"]}},"00962":{}}')
    assert list(audit.stream_train_objects(stream)) == [("00961", {"01-09-2024": {"NAN": ["01M"]}}), ("00962", {})]
    with pytest.raises(ValueError, match="Duplicate nested JSON key"):
        list(audit.stream_train_objects(io.StringIO('{"00961":{"date":{},"date":{}}}')))


def test_station_grouping_uses_the_same_rows_for_both_time_bases():
    first = audit.inspect_event(event_row("AAA", "09:10 AM", "09:20 AM", "10.0", "09:10 AM", "09:20 AM", "10.0"),
                               [stop(1, "AAA", 550, 550)])
    second = audit.inspect_event(event_row("AAA", "09:12 AM", "09:12 AM", "0.0", "09:12 AM", "09:12 AM", "0.0"),
                                [stop(1, "AAA", 552, 552)])
    arrivals = audit.StationArrivals()
    arrivals.add("AAA", 1440, first)
    arrivals.add("AAA", 1440, second)
    result = arrivals.summary()["widths_minutes"][15]
    assert result["scheduled_time"]["nonempty_windows"] == 1
    assert result["scheduled_time"]["window_mean_delay_minutes"]["mean"] == 5
    assert result["candidate_actual_time"]["single_arrival_windows"] == 2
    assert result["event_bucket_changes_scheduled_to_actual"] == 1
