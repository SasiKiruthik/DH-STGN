"""Reconcile original records, typed artifacts, and cutoff-local evidence."""

from collections import Counter

import polars as pl

from .release import END, check, equal_frame, json_read, minutes


OBSERVATION_FIELDS = {
    "train": "train_number", "date": "date_key_raw", "station": "station_code",
    "sch_arr": "scheduled_arrival_clock_raw", "act_arr": "reported_actual_arrival_clock_raw",
    "arr_delay": "arrival_delay_raw", "sch_dep": "scheduled_departure_clock_raw",
    "act_dep": "reported_actual_departure_clock_raw", "dep_delay": "departure_delay_raw",
}
SCHEDULE_FIELDS = {
    "stnSerialNumber": "route_serial_raw", "trainNumber": "train_number", "trainName": "train_name",
    "station_code": "station_code", "station_name": "station_name", "distance": "distance_from_origin_raw",
    "arrivalTime": "scheduled_arrival_clock_raw", "departureTime": "scheduled_departure_clock_raw",
}


def csv_text(path, rename):
    return pl.read_csv(path, infer_schema=False, empty_string_is_null=False).select(list(rename)).rename(rename)


def source_check(release):
    obs = release.read("task2", "train_observations")
    original = csv_text(release.raw("observations"), OBSERVATION_FIELDS).with_row_index("source_row_number", offset=1)
    raw_fields = ["source_row_number", *OBSERVATION_FIELDS.values()]
    equal_frame(obs.select(raw_fields), original.select(raw_fields), "Raw train visit order, codes, clocks and label strings")
    label_fields = ["arrival_delay_minutes", "departure_delay_minutes"]
    typed = original.select(pl.col(raw).cast(pl.Float64).cast(pl.Int32).alias(out)
                            for raw, out in zip(("arrival_delay_raw", "departure_delay_raw"), label_fields, strict=True))
    equal_frame(obs.select(label_fields), typed, "Release delay labels in minutes")
    check(obs.schema["train_number"] == pl.String and obs.schema["station_code"] == pl.String, "Identifier dtype changed")
    prefix = f"{release.sources['release_id']}:observations:{release.sources['files']['observations']['sha256']}:"
    lineage = obs.select((pl.lit(prefix) + pl.col("source_row_number").cast(pl.String)).alias("source_row_id"))
    equal_frame(obs.select("source_row_id"), lineage, "Stable raw row lineage IDs")
    del original, typed, lineage
    check(obs.height == 1282325 and obs["train_number"].n_unique() == 3892, "Raw observation or service population differs")
    leading = obs.filter(pl.col("train_number").str.starts_with("0"))["train_number"].n_unique()
    nan = obs.filter(pl.col("station_code") == "NAN").height
    tma = obs.filter(pl.col("station_code") == "TMA").height
    check((leading, nan, tma) == (745, 246, 30), "Leading zeros, NAN or TMA not conserved")
    check(obs.filter((pl.col("station_code") == "TMA") & pl.col("station_mapped")).is_empty(), "TMA received an invented mapping")
    check(obs.select((pl.col("arrival_delay_minutes") != pl.col("departure_delay_minutes")).sum()).item() == 0,
          "The two reported source labels differ after preprocessing")
    provenance = ["verified_actual_arrival_timestamp", "verified_actual_departure_timestamp",
                  "arrival_observation_available_at", "departure_observation_available_at"]
    check(all(obs[name].null_count() == obs.height for name in provenance)
          and not obs["independent_departure_provenance"].any() and not obs["strict_historical_forecasting_eligible"].any(),
          "Unsupported event time, availability or departure supervision")
    verified3 = release.read("task3", "train_prediction_targets")
    carry = ["source_row_number", "source_row_id", "train_number", "station_code", "date_key_raw", "station_mapped",
             "station_zone", "matched_schedule_source_row", "arrival_delay_raw", "departure_delay_raw", *label_fields,
             "valid_reported_arrival_label", "valid_reported_departure_label", "independent_departure_provenance",
             "strict_historical_forecasting_eligible", "retrospective_arrival_timing_eligible", *provenance,
             "candidate_scheduled_arrival", "candidate_scheduled_departure",
             "candidate_reported_actual_arrival", "candidate_reported_actual_departure"]
    equal_frame(verified3.select(carry), obs.select(carry), "Task 3 source and target lineage")
    check(not verified3.filter(pl.col("severe_delay") != (pl.col("arrival_delay_minutes") >= 60).cast(pl.Int8)).height,
          "Task 3 severe labels differ")
    check(not any(name.startswith(("actual_dwell", "additional_dwell")) for name in verified3.columns), "Synthetic dwell field exists")

    schedules = release.read("task2", "train_schedules")
    original_schedule = csv_text(release.raw("schedule"), SCHEDULE_FIELDS).with_row_index("source_row_number", offset=1)
    equal_frame(schedules.select(original_schedule.columns), original_schedule, "Raw schedule visits and strings")
    service_occurrence = Counter()
    station_occurrence = Counter()
    ranks, occurrences = [], []
    for train, station in schedules.select("train_number", "station_code").iter_rows():
        service_occurrence[train] += 1
        station_occurrence[train, station] += 1
        ranks.append(service_occurrence[train])
        occurrences.append(station_occurrence[train, station])
    check(ranks == schedules["route_file_order"].to_list() and occurrences == schedules["station_occurrence_in_file_order"].to_list(),
          "Static route and repeated station occurrence numbers differ")
    station = release.read("task2", "station_metadata")
    zone_source = json_read(release.raw("station_zones"))
    check(dict(station.select("station_code", "station_zone").iter_rows()) == zone_source and station.height == 4735,
          "Station metadata disagrees with the original zone map")
    topology = release.read("task2", "railway_topology")
    topology_raw = csv_text(release.raw("topology"), {"from": "from_station_code", "to": "to_station_code",
                                                     "distance": "distance_raw", "ntrains": "ntrains_raw"}).with_row_index("source_row_number", offset=1)
    equal_frame(topology.select(topology_raw.columns), topology_raw, "Raw undirected topology")
    for raw_name, number in (("distance_raw", "distance_km"), ("ntrains_raw", "ntrains")):
        equal_frame(topology.select(number), topology_raw.select(pl.col(raw_name).cast(pl.Int32).alias(number)), "Parsed topology values")
    check(schedules.height == 85055 and topology.height == 9336, "Schedule or topology population differs")
    evidence = {"original_observations": obs.height, "normalized_original_labels": obs.height * 2,
                "original_schedule_rows": schedules.height, "station_records": station.height,
                "original_topology_rows": topology.height, "leading_zero_train_ids": leading,
                "literal_NAN_observations": nan, "unmapped_TMA_observations": tma,
                "repeated_schedule_occurrences": sum(value > 1 for value in occurrences),
                "timing_exclusions_task2": dict(obs["retrospective_timing_first_exclusion"].value_counts().iter_rows()),
                "departure_valid": obs["valid_reported_departure_label"].sum(), "independent_departure_count": 0,
                "strict_eligible": 0}
    return evidence, obs, schedules, station, topology, verified3


def independent_arrivals(obs, schedules, station):
    clocks = ["scheduled_arrival_clock_minute", "scheduled_departure_clock_minute"]
    key = ["train_number", "station_code", *clocks]
    lookup = (schedules.group_by(key).agg(
        pl.len().alias("clock_matches"),
        pl.col("source_row_number").first().alias("schedule_row"),
        pl.col("candidate_arrival_offset_minutes").first().alias("arrival_offset"),
        pl.col("route_serial_order").first().alias("position"),
        pl.col("route_order_conflict").first().alias("order_conflict"),
        pl.col("route_file_order").first().alias("file_position"),
    ).filter(pl.col("clock_matches") == 1))
    routes = schedules.group_by("train_number").len().rename({"len": "total_stops"})
    events = (
        obs.select("source_row_number", "date_key_raw", "date_key", "matched_schedule_source_row",
                   "reported_actual_arrival_clock_minute", "arrival_delay_minutes", *key)
        .join(lookup, on=key, how="inner", validate="m:1")
        .join(routes, on="train_number", validate="m:1")
        .filter(pl.col("station_code").is_in(station["station_code"].implode())
                & pl.col("train_number").str.contains(r"^\d{5}$")
                & ~pl.col("order_conflict") & (pl.col("position") == pl.col("file_position"))
                & (pl.col("arrival_delay_minutes").abs() < 1440)
                & ((pl.col("arrival_offset") + pl.col("arrival_delay_minutes")) % 1440 == pl.col("reported_actual_arrival_clock_minute")))
        .with_columns((minutes("date_key") + pl.col("arrival_offset") + pl.col("arrival_delay_minutes")).alias("event_minute"),
                      pl.concat_str("train_number", "date_key_raw", separator="/").alias("candidate_run_id"),
                      (pl.col("position") == pl.col("total_stops")).alias("terminal"))
    )
    check(events.filter(pl.col("matched_schedule_source_row") != pl.col("schedule_row")).is_empty(),
          "Cutoff-local clock match disagrees with Task 2 source row")
    events = (events.sort("event_minute", "source_row_number")
              .unique(["candidate_run_id", "position"], keep="first", maintain_order=True)
              .filter(pl.col("event_minute").is_between(0, END - 1))
              .select("source_row_number", "candidate_run_id", "train_number", "station_code", "schedule_row",
                      "position", "terminal", "event_minute", pl.col("arrival_delay_minutes").alias("delay")))
    check(events.height == 1182876, f"Cutoff-local history coverage changed: {events.height}")
    return events
