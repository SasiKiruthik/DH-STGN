"""Check feature arithmetic and frozen training fit populations."""

import math
from datetime import timedelta

import numpy as np
import polars as pl

from .release import BOUNDS, ORIGIN, TOL, check, equal_frame, json_read, minutes, partition
from .target_checks import close_numeric


def near(actual, expected, label):
    if expected is None:
        check(actual is None, f"{label}: missing history encoded as a numeric value")
    else:
        check(actual is not None and np.isclose(actual, expected, rtol=0, atol=1e-7), f"{label}: feature arithmetic differs")


def verify_training_parameters(release, graph_moments):
    params = json_read(release.folders["task3"] / "normalization_parameters.json")
    graph = json_read(release.folders["task4"] / "graph_normalization_parameters.json")
    check(params["fit_partition"] == graph["fit_partition"] == "train", "Frozen fitting scope differs")
    task3_columns = 0
    for table, fit in params["tables"].items():
        data = release.scan("task3", table)
        anchor = "available_from" if table == "baseline_station_features" else "prediction_cutoff"
        wrong = data.filter(~partition(minutes(anchor)).eq_missing(pl.col("split"))).select(pl.len()).collect().item()
        check(wrong == 0, f"{table}: fit-population partition differs from wall-clock boundaries")
        training = data.filter(pl.col("split") == "train")
        fields = fit["standardize"]
        aggregates = [pl.len().alias("__rows")]
        for name in fields:
            col = pl.col(name).cast(pl.Float64)
            aggregates.extend([col.count().alias(name+"_n"), col.mean().alias(name+"_mean"),
                               col.std(ddof=0).alias(name+"_std")])
        values = training.select(aggregates).collect().row(0, named=True)
        check(values["__rows"] == fit["training_rows"], f"{table}: frozen training row count differs")
        for name, frozen in fields.items():
            n = values[name+"_n"]
            mean = values[name+"_mean"] or 0.0
            std = values[name+"_std"] or 0.0
            scale = std if n and std > 0.0 else 1.0
            check(n == frozen["training_nonnull_count"] and np.isclose(mean, frozen["mean"], rtol=1e-10, atol=TOL)
                  and np.isclose(scale, frozen["scale"], rtol=2e-7, atol=1e-7)
                  and bool(n and not std) == frozen["zero_variance"], f"{table}.{name}: frozen training mean/scale/count differs")
        for name, vocab in fit["categories"].items():
            members = training.select(pl.col(name).drop_nulls().unique().sort()).collect().to_series().to_list()
            check({str(v): i+1 for i, v in enumerate(members)} == vocab and 0 not in vocab.values(),
                  f"{table}.{name}: categories include or omit training population members")
        task3_columns += len(fields) + len(fit["categories"])
    for group, fields in graph["fitted"].items():
        graph_moments[group].verify(fields, group)
    check(0 not in params["tables"]["train_features"]["categories"]["train_number"].values(), "Unknown index collided with service classes")
    return {"verified_training_fit_fields_task3": task3_columns,
            "verified_frozen_graph_statistics": sum(map(len, graph["fitted"].values())),
            "fitting_boundary_start_minute": BOUNDS["train"][0], "fitting_boundary_end_exclusive_minute": BOUNDS["train"][1],
            "audit_only_recomputed_aggregates": True}


def check_train_features(release, events):
    data = release.read("task3", "train_features")
    picks = []
    for split in BOUNDS:
        section = data.filter(pl.col("split") == split)
        positions = [0, section.height//4, section.height//2, 3*section.height//4, section.height-1]
        picks.extend(section.row(i, named=True) for i in positions)
    small = events.filter(pl.col("train_number").is_in(pl.Series([x["train_number"] for x in picks]).unique().implode()))
    by_train = {name: (rows["event_minute"].to_numpy(), rows["delay"].to_numpy(), rows["source_row_number"].to_numpy())
                for (name,), rows in small.sort("event_minute", "source_row_number").partition_by("train_number", as_dict=True).items()}
    for row in picks:
        minute = int((row["prediction_cutoff"] - ORIGIN).total_seconds() // 60)
        clock, values, sources = by_train[row["train_number"]]
        before = clock < minute
        history = values[before]
        check(len(history) and sources[before][-1] == row["latest_source_row_number"], "Latest service source key differs")
        checks = {"latest_arrival_delay_minutes": history[-1], "historical_arrival_count": len(history),
                  "previous_arrival_delay_minutes": history[-2] if len(history)>1 else None,
                  "since_latest_minutes": minute-clock[before][-1], "historical_mean_minutes": np.mean(history),
                  "historical_std_minutes": np.std(history), "historical_max_minutes": np.max(history),
                  "historical_median_minutes": np.median(history), "historical_delayed_ratio": np.mean(history>0),
                  "historical_severe_ratio": np.mean(history>=60)}
        for h in (1, 3, 6, 24, 168):
            window = values[before & (clock >= minute - h*60)]
            for name, stat in (("mean_minutes", np.mean), ("std_minutes", np.std), ("max_minutes", np.max),
                               ("count", len), ("severe_ratio", lambda a: np.mean(a >= 60))):
                checks[f"rolling_{h}h_{name}"] = stat(window) if len(window) or name == "count" else None
        for name, value in checks.items():
            near(row[name], value, f"{row['split']} train {name}")
    return len(picks)


def station_hours(release, events):
    keys = ["station_code", "history_hour"]
    observed = (events.with_columns((pl.col("event_minute") // 60).cast(pl.Int16).alias("history_hour"))
                .group_by(keys).agg(
                    pl.col("delay").sum().cast(pl.Int64).alias("arrival_sum_minutes"), pl.col("delay").max().alias("arrival_max_minutes"),
                    pl.col("delay").mean().alias("arrival_mean_minutes"), pl.col("delay").median().alias("arrival_median_minutes"),
                    pl.col("delay").std(ddof=0).alias("arrival_std_minutes"), pl.len().cast(pl.Int32).alias("arrival_count"),
                    pl.col("candidate_run_id").n_unique().cast(pl.Int32).alias("train_run_count"),
                    (pl.col("delay") > 0).mean().alias("delayed_ratio"), (pl.col("delay") >= 60).mean().alias("severe_ratio"),
                ).sort(keys))
    published = release.read("task3", "station_hour_observations").sort(keys)
    floats = ["arrival_mean_minutes", "arrival_median_minutes", "arrival_std_minutes", "delayed_ratio", "severe_ratio"]
    equal_frame(published.select(observed.drop(floats).columns), observed.drop(floats), "All station-hour historical counts, sums and extrema")
    for name in floats:
        close_numeric(published, observed, name)
    check(published["has_observations"].all() and published.select(
        ((minutes("available_from") - minutes("history_interval_start") != 60) |
         (minutes("history_interval_start") != pl.col("history_hour").cast(pl.Int32) * 60)).sum()).item() == 0,
          "Station-hour history availability boundary differs")
    return observed


def check_stations_and_calendar(release, observed, stations, neighbours):
    fields = release.read("task3", "temporal_features")
    for row in fields.iter_rows(named=True):
        time = ORIGIN + timedelta(hours=row["cutoff_hour"])
        hr, dow = time.hour, time.weekday()
        check(time == row["prediction_cutoff"] and (hr, dow, dow >= 5) ==
              (row["hour_of_day"], row["day_of_week"], row["weekend"]), "Calendar indexing differs")
        for name, value in {"hour_sin": math.sin(2*math.pi*hr/24), "hour_cos": math.cos(2*math.pi*hr/24),
                            "day_sin": math.sin(2*math.pi*dow/7), "day_cos": math.cos(2*math.pi*dow/7)}.items():
            near(row[name], value, f"calendar {name}")
    station_names = stations["station_code"].to_list()
    maximum = stations["station_degree"].arg_max()
    selected = sorted({0, 17, 117, 4734, maximum})
    subset = {station_names[i] for i in selected}
    neighbor_names = {i: [station_names[j] for j in neighbours[i]] for i in selected}
    all_required = subset.union(*(set(v) for v in neighbor_names.values()))
    cols = ["arrival_sum_minutes", "arrival_count", "train_run_count", "delayed_ratio", "severe_ratio"]
    observed_index = {(code, hour): values for code, hour, *values in observed.filter(
        pl.col("station_code").is_in(list(all_required))).select("station_code", "history_hour", *cols).iter_rows()}
    by_station = {station_names[i]: i for i in selected}
    fallback = [0, 0, 0, None, None]
    hours = sorted({slot for left, right in BOUNDS.values() for slot in (left//60, (left+right)//120, right//60-1)})
    samples = (release.scan("task3", "station_features").filter(pl.col("station_code").is_in(sorted(subset))
               & pl.col("cutoff_hour").is_in(hours)).collect())
    check(samples.height == len(hours)*len(selected), "Station history sample incomplete")
    for row in samples.iter_rows(named=True):
        code, t = row["station_code"], row["cutoff_hour"]
        key = by_station[code]
        get = lambda h: observed_index.get((code, h), fallback)
        prev = get(t-1)
        check(row["station_degree"] == len(neighbours[key]), "Station input degree differs")
        near(row["previous_hour_train_run_count"], prev[2], "Distinct historical train-run count")
        near(row["previous_hour_delayed_ratio"], prev[3], "Lagged delayed proportion")
        near(row["previous_hour_severe_ratio"], prev[4], "Lagged severe proportion")
        neighbour = [observed_index.get((s,t-1), fallback) for s in neighbor_names[key]]
        total, count = (sum(x[i] for x in neighbour) for i in (0,1))
        near(row["neighbor_previous_hour_mean_minutes"], total/count if count else None, "Lagged neighbour arrival-weighted mean")
        check(row["neighbor_previous_hour_count"] == count and row["neighbor_previous_hour_has_history"] == (count > 0),
              "Lagged neighbour missingness differs")
        for h in (1,2,3,6,12,24,48,168):
            total, count, *_ = get(t-h)
            near(row[f"lag_{h}h_mean_minutes"], total/count if count else None, "Station lagged mean")
            check(row[f"lag_{h}h_count"] == count and row[f"lag_{h}h_has_history"] == (count>0), "Station lagged mask differs")
        for h in (3,6,12,24,168):
            prior = [get(k) for k in range(max(0,t-h),t)]
            total, count = (sum(x[i] for x in prior) for i in (0,1))
            near(row[f"rolling_{h}h_mean_minutes"], total/count if count else None, "Station weighted rolling mean")
            check(row[f"rolling_{h}h_count"] == count and row[f"rolling_{h}h_has_history"] == (count>0)
                  and row[f"rolling_{h}h_valid_hours"] == sum(x[1]>0 for x in prior), "Station rolling mask differs")
    return {"full_calendar_hours": fields.height, "station_feature_samples": samples.height,
            "sample_station_ids": len(selected), "sample_hours": hours}
