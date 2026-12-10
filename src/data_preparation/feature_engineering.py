"""Build and validate two independent Task 3 stages before publication."""

import logging
import platform
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import yaml

from .chronological_splitting import Grid
from .feature_validation import analyze_table, read_json, require, verify_inputs, verify_targets, write_table
from .preprocessing import process_peak_rss, write_json
from .source_loader import sha256_file
from .spatial_features import route_features, spatial_features, timetable_slots
from .station_features import baseline_features, hourly_arrivals, station_feature_blocks
from .target_construction import TARGET_COLUMNS, station_targets, train_targets
from .temporal_features import calendar
from .train_features import HISTORY_COLUMNS, attach_route_context, history_events, train_feature_blocks


LOG = logging.getLogger(__name__)
VERSION = "rstgcn_features_v1"


def count_values(frame, column):
    return {str(row[column]): row["len"] for row in frame.group_by(column).len().sort(column).to_dicts()}


def target_statistics(visits, first, second, hourly, station_count, grid):
    eligible = visits.filter("target_candidate_eligible")
    on_time = eligible.group_by("split", "severe_delay").len().sort("split", "severe_delay")
    intersect = first.join(second, on=["station_code", "target_hour", "split"], suffix="_scheduled")
    difference = (intersect["target_mean_minutes"] - intersect["target_mean_minutes_scheduled"]).abs()
    union_hours = first.height + second.height - intersect.height
    overlap = {
        "task2_timing_ineligible": visits.height - visits["retrospective_arrival_timing_eligible"].sum(),
        "actual_outside_supervised_grid_or_null": visits.height - visits["actual_in_supervised_grid"].sum(),
        "scheduled_outside_supervised_grid_or_null": visits.height - visits["scheduled_in_supervised_grid"].sum(),
        "different_or_unassessed_partition": visits.height - visits["common_partition"].sum(),
        "run_crosses_split_all_source_rows": visits["run_crosses_split"].sum(),
        "unmapped_station": visits.height - visits["station_mapped"].sum(),
    }
    return {
        "train_visit_candidates_all": visits.height,
        "train_visit_candidates_eligible": eligible.height,
        "train_visit_counts_by_split": count_values(eligible, "split"),
        "label_class_distribution": on_time.to_dicts(),
        "reported_arrival_label_valid": visits["valid_reported_arrival_label"].sum(),
        "reported_departure_label_valid": visits["valid_reported_departure_label"].sum(),
        "independent_departure_support": visits["independent_departure_provenance"].sum(),
        "strict_forecasting_support": visits["strict_historical_forecasting_eligible"].sum(),
        "exclusive_train_exclusions": count_values(visits, "first_exclusion"),
        "overlapping_train_masks": overlap,
        "candidate_runs_crossing_partitions": visits.filter("run_crosses_split")["candidate_run_id"].n_unique(),
        "source_rows_of_crossing_runs": visits["run_crosses_split"].sum(),
        "eligible_runs_each_in_one_split": eligible["candidate_run_id"].n_unique(),
        "eligible_delay_distribution_minutes": {
            "minimum": eligible["arrival_delay_minutes"].min(), "maximum": eligible["arrival_delay_minutes"].max(),
            "mean": eligible["arrival_delay_minutes"].mean(),
            "skewness": eligible["arrival_delay_minutes"].cast(pl.Float64).skew(bias=True),
            "quantiles_p01_p25_p50_p75_p99": [eligible["arrival_delay_minutes"].quantile(q, interpolation="linear")
                                            for q in (.01, .25, .5, .75, .99)],
            "original_whole_day_labels_preserved": visits.filter(pl.col("arrival_delay_minutes") >= 1440).height,
        },
        "station_grid_rows": station_count * grid.hours,
        "station_hour_history_observation_counts": {"0": station_count * grid.hours - hourly.height} | count_values(hourly, "arrival_count"),
        "actual_target_observation_counts": count_values(first, "eligible_observation_count"),
        "scheduled_target_observation_counts": count_values(second, "eligible_observation_count"),
        "sensitivity": {
            "common_eligible_visits": eligible.height,
            "visits_changing_hour": eligible.filter(pl.col("candidate_actual_hour") != pl.col("candidate_scheduled_hour")).height,
            "actual_nonempty_hours": first.height, "scheduled_nonempty_hours": second.height,
            "shared_nonempty_hours": intersect.height, "nonempty_hour_union": union_hours,
            "shared_hours_with_different_means": int((difference > 0).sum()),
            "shared_hours_mean_absolute_difference_minutes": difference.mean(),
        },
    }


def train_window_evidence(path, windows):
    scans = []
    for current, previous in zip(windows, (None, *windows[:-1]), strict=True):
        name = f"rolling_{current}h_count"
        scans += [(pl.col(name) > 0).sum().alias(f"window_{current}h_has_history"), pl.col(name).mean().alias(f"window_{current}h_mean_count")]
        if previous is not None:
            scans.append((pl.col(name) == pl.col(f"rolling_{previous}h_count")).sum().alias(f"window_{current}h_same_as_{previous}h"))
    return pl.scan_parquet(path).select(scans).collect().row(0, named=True)


def build_stage(stage, input_dir, config, contract, grid):
    started = perf_counter()
    timestamps = {}
    batch_rows = config["parquet_batch_rows"]

    def save(name, data):
        begin = perf_counter()
        LOG.info("Writing %s", name)
        write_table(stage / f"{name}.parquet", data, batch_rows, contract["tables"][name])
        timestamps[name] = round(perf_counter() - begin, 3)

    schedule = pl.read_parquet(input_dir / "train_schedules.parquet")
    routes = route_features(schedule)
    stations, edges, adjacency = spatial_features(pl.read_parquet(input_dir / "station_metadata.parquet"),
                                                 pl.read_parquet(input_dir / "railway_topology.parquet"))
    slots = timetable_slots(routes)
    for name, frame in (("route_features", routes), ("spatial_features", stations), ("topology_features", edges), ("timetable_slots", slots)):
        save(name, frame)

    index = grid.cutoff_index().with_columns(calendar("prediction_cutoff"))
    save("temporal_features", index)
    observations = pl.read_parquet(input_dir / "train_observations.parquet", columns=list(dict.fromkeys(TARGET_COLUMNS + HISTORY_COLUMNS)))
    severe = config["severe_threshold_minutes"]
    begin = perf_counter()
    arrivals, departures = (history_events(observations, routes, grid, event) for event in ("arrival", "departure"))
    hourly = hourly_arrivals(arrivals, severe)
    timestamps["prepare_cutoff_local_history"] = round(perf_counter() - begin, 3)
    save("station_hour_observations", hourly.with_columns(
        grid.timestamp(pl.col("history_hour").cast(pl.Int32) * 60).alias("history_interval_start"),
        grid.timestamp((pl.col("history_hour").cast(pl.Int32) + 1) * 60).alias("available_from"),
    ))
    save("train_features", (attach_route_context(frame, routes) for frame in
                           train_feature_blocks(arrivals, routes, grid, config["train_windows_hours"], severe)))
    save("station_features", station_feature_blocks(hourly, stations, adjacency, slots, grid, config, index))
    save("baseline_station_features", baseline_features(hourly, departures, slots, grid))
    baseline_rows = {"eligible_arrival_events": arrivals.height, "eligible_departure_events": departures.height}
    del arrivals, departures

    begin = perf_counter()
    visits = train_targets(observations, routes, grid, severe)
    primary, actual_members = station_targets(visits, "candidate_actual_hour", "actual")
    sensitivity, scheduled_members = station_targets(visits, "candidate_scheduled_hour", "scheduled")
    membership = pl.concat([actual_members, scheduled_members])
    intervals, purged = grid.intervals()
    timestamps["prepare_supervision"] = round(perf_counter() - begin, 3)
    for name, frame in (("train_prediction_targets", visits), ("station_prediction_targets", primary),
                        ("station_targets_scheduled_sensitivity", sensitivity),
                        ("hierarchical_target_membership", membership), ("station_target_intervals", intervals)):
        save(name, frame)
    del visits, primary, sensitivity, membership, actual_members, scheduled_members

    reader = lambda name: pl.read_parquet(stage / f"{name}.parquet")
    begin = perf_counter()
    visits, membership, primary, sensitivity = map(reader, ("train_prediction_targets", "hierarchical_target_membership",
                                                           "station_prediction_targets", "station_targets_scheduled_sensitivity"))
    targets = verify_targets(visits, observations, membership, primary, sensitivity, reader("station_target_intervals"), grid, stations.height)
    stats = target_statistics(visits, primary, sensitivity, hourly, stations.height, grid)
    del visits, membership, primary, sensitivity, observations
    stats.update({"targets_per_horizon": targets, "history_events": baseline_rows,
                  "hierarchical_membership_reconciled": True, "hierarchical_membership_views": ["actual", "scheduled"],
                  "train_rolling_window_evidence": train_window_evidence(stage / "train_features.parquet", config["train_windows_hours"]),
                  "components": stations.select("released_component_id", "released_component_size").unique().sort("released_component_id").to_dicts(),
                  "invalid_distance_edges_retained": edges.filter(~pl.col("valid_topology_distance")).height})
    timestamps["target_readback_validation"] = round(perf_counter() - begin, 3)

    begin = perf_counter()
    tables, fits = {}, {}
    for name, spec in contract["tables"].items():
        LOG.info("Fingerprinting and validating %s", name)
        tables[name], fit = analyze_table(stage / f"{name}.parquet", spec)
        if fit is not None:
            fits[name] = fit
    require(tables["station_features"]["rows"] == 3409200 and tables["temporal_features"]["rows"] == 720,
            "Incomplete station and hour grid")
    require(tables["train_prediction_targets"]["rows"] == 1282325, "Lost source observations")
    timestamps["logical_readback_and_normalization"] = round(perf_counter() - begin, 3)
    norm = {"fit_partition": "train", "unit": "per feature per table", "fit_population": "Partition-eligible causal feature rows at issue time",
            "unknown_category_index": 0, "standardization": "(x - training mean) / training population SD, with unit scale at zero variance",
            "missing_encoding": "training mean then scaled zero with __missing flag", "quantiles": "every 97th training row before null filtering",
            "tables": fits}
    split = {
        "version": VERSION, "setting": config["setting"], "intervals": grid.bounds(),
        "time_basis": config["time_basis"], "availability_proxy": config["availability_proxy"],
        "strict_historical_forecasting": False, "station_horizons_hours": config["station_horizons_hours"],
        "whole_run_quarantine": "Candidate Task 2 scheduled and actual times span different partitions, context, or outside grid.",
        "candidate_runs_quarantined": stats["candidate_runs_crossing_partitions"],
        "train_sampling": "Unassigned issue time and lead. Eligible rows are visit candidates.",
        "purged_station_cutoffs": [{"split": s, "cutoff_minute_from_origin": t, "horizon_hours": h} for s, t, h in purged],
        "purged_station_rows": len(purged) * stations.height, "target_counts": targets,
        "history_from_validation_and_test": "Earlier eligible observations are available to later cutoff inputs. Normalization is frozen.",
    }
    runtime = {"wall_seconds": round(perf_counter() - started, 3), "per_stage_seconds": timestamps,
               "process_peak_rss_bytes": process_peak_rss()}
    return tables, stats, norm, split, runtime


def remove_stage(path, parent, filenames):
    if not path.exists():
        return
    require(path.resolve() == path and path.parent == parent and path.name.startswith(".rstgcn_features_v1-stage-"),
            "Unexpected staging path")
    files = list(path.iterdir())
    require(all(file.name in filenames and file.is_file() and not file.is_symlink() for file in files), "Unexpected staging contents")
    for file in files:
        file.unlink()
    path.rmdir()


def build_features(root, test_gate):
    config_path = root / "configs/feature_engineering.yaml"
    schema_path = root / "configs/feature_schema.json"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    contract = read_json(schema_path)
    require(config["version"] == contract["version"] == VERSION and config["severe_threshold_minutes"] == 60
            and config["station_interval_minutes"] == 60 and config["context_hours"] == 168
            and config["strict_historical_eligible"] is False, "Task 3 configuration is outside the approved protocol")
    grid = Grid.from_config(config)
    parent = root / "data/preprocessed"
    destination = parent / config["dataset_version"]
    require(not destination.exists(), f"Task 3 destination already exists: {destination}")
    reports = root / "reports/data_audit"
    require(not any((reports / f"feature_engineering_report.{ext}").exists() for ext in ("md", "json")),
            "Task 3 report already exists")
    before = verify_inputs(root, config)
    tests_before = test_gate()
    parent.mkdir(exist_ok=True)
    require(parent.resolve().is_relative_to(root), "Staging directory escapes repository")
    input_dir = root / "data/interim/rstgcn_v1"
    filenames = {f"{name}.parquet" for name in contract["tables"]} | {
        "feature_manifest.json", "split_manifest.json", "normalization_parameters.json",
    }
    stages, runtimes = [], []
    try:
        expected = None
        for run in (1, 2):
            stage = Path(tempfile.mkdtemp(prefix=".rstgcn_features_v1-stage-", dir=parent))
            stages.append(stage)
            LOG.info("Starting independent materialization %d", run)
            tables, stats, norm, split, runtime = build_stage(stage, input_dir, config, contract, grid)
            require(verify_inputs(root, config) == before, f"Input changed during run {run}")
            logical = {name: {key: value for key, value in item.items() if key not in ("file_sha256", "bytes")}
                       for name, item in tables.items()}
            check = (logical, stats, norm, split)
            if expected is None:
                expected = check
                published_tables = tables
            else:
                require(check == expected, "Independent feature builds differ in logical values, split or normalization")
            runtimes.append(runtime)
        manifest = {
            "version": VERSION, "dataset_version": config["dataset_version"], "config": config,
            "configuration_sha256": sha256_file(config_path), "schema_contract_sha256": sha256_file(schema_path),
            "environment": {"python": platform.python_version(), "polars": pl.__version__, "numpy": np.__version__},
            "inputs": before, "deterministic_rerun": True, "strict_historical_forecasting_eligible": 0,
            "availability": "Candidate event minutes are retrospective proxies only; verified availability is null",
            "independent_departure_supervision": False, "dataset": "Official RSTGCN September 2024",
            "external_datasets": [], "tables": published_tables,
            "normalized_access": "src.data_preparation.feature_normalization.iter_model_inputs",
            "sparse_contract": "Cross temporal_features with spatial_features for station-hours, and station_target_intervals "
                               "with spatial_features for forecast keys. Left join on station and target hour. Absent targets are null "
                               "with count 0 and target_available=false. Join membership to the interval index only for supervision.",
        }
        tests_after = test_gate()
        validation = {"integrity_before": before, "integrity_after": verify_inputs(root, config),
                      "tests": {"before": tests_before, "after": tests_after},
                      "runs": runtimes, "deterministic_rerun": True, "statistics": stats,
                      "feature_manifest": manifest, "split_manifest": split, "normalization": norm}
        require(validation["integrity_after"] == before, "Input integrity drift before publication")
        write_json(stages[0] / "feature_manifest.json", manifest)
        write_json(stages[0] / "split_manifest.json", split)
        write_json(stages[0] / "normalization_parameters.json", norm)
        require({x.name for x in stages[0].iterdir()} == filenames, "Staging inventory mismatch")
        require(not destination.exists(), "Task 3 destination appeared during validation")
        stages[0].rename(destination)
        return validation
    finally:
        for stage in stages:
            remove_stage(stage, parent, filenames)
