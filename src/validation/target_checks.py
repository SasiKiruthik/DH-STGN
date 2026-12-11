"""Recheck source visit eligibility, forecast issuance and hierarchical targets."""

from datetime import timedelta

import numpy as np
import polars as pl

from .release import BOUNDS, ORIGIN, SUPERVISED, TOL, check, equal_frame, minutes, partition


FAMILIES = {"hourly_joint": (1871848, 1444685, 659039), "event_driven": (2513012, 2015574, 735193)}
GROUP = ["view", "split", "target_hour", "station_code"]
ALIGN = ["view", "split", "cutoff_hour", "horizon_hours", "target_hour", "station_code"]


def independent_cohort(views):
    source = views.select(
        "source_row_number", "candidate_run_id", "date_key_raw", "train_number", "station_code",
        (pl.col("train_number") + pl.lit("/") + pl.col("date_key_raw")).alias("_run"),
        minutes("candidate_reported_actual_arrival").alias("actual_minute"),
        minutes("candidate_scheduled_arrival").alias("scheduled_minute"),
        "arrival_delay_minutes", "departure_delay_minutes", "matched_schedule_source_row",
        "retrospective_arrival_timing_eligible", "target_candidate_eligible", "first_exclusion", "run_crosses_split", "split",
    ).with_columns(partition("actual_minute").alias("actual_split"), partition("scheduled_minute").alias("scheduled_split"))
    check(source["candidate_run_id"].equals(source["_run"]), "Candidate run origin key changed")
    labels = pl.concat([source.select("candidate_run_id", pl.when(pl.col(time).is_not_null())
                                     .then(pl.col(split).fill_null("outside")).alias("partition"))
                        for time, split in (("actual_minute", "actual_split"), ("scheduled_minute", "scheduled_split"))])
    crossing = (labels.filter(pl.col("partition").is_not_null()).unique()
                .group_by("candidate_run_id").len().filter(pl.col("len") > 1)["candidate_run_id"])
    source = source.with_columns(pl.col("candidate_run_id").is_in(crossing.implode()).alias("_cross"))
    check(source["_cross"].equals(source["run_crosses_split"]), "Task 3 whole-run quarantine mask differs")
    actual, scheduled = (source[name].to_numpy() for name in ("actual_split", "scheduled_split"))
    inside, scheduled_inside = np.isin(actual, SUPERVISED), np.isin(scheduled, SUPERVISED)
    reasons = np.select([
        ~source["retrospective_arrival_timing_eligible"].to_numpy(),
        actual == "context", ~inside, ~scheduled_inside, actual != scheduled, source["_cross"].to_numpy(),
    ], ["task2_timing_screen", "context_only", "actual_outside_supervised_grid", "scheduled_outside_supervised_grid",
        "actual_scheduled_partition_disagreement", "candidate_run_crosses_boundary"], default="eligible")
    check(np.array_equal(reasons, source["first_exclusion"].to_numpy()), "Task 3 exclusion accounting differs")
    same = reasons == "eligible"
    check(np.array_equal(same, source["target_candidate_eligible"].to_numpy()), "Task 3 eligible visit mask differs")
    eligible = source.filter(pl.Series(same))
    check(eligible["actual_split"].equals(eligible["split"]), "Task 3 assigned split differs")
    split_counts = dict(eligible["split"].value_counts().iter_rows())
    check(split_counts == {"train": 579195, "validation": 49962, "test": 145878}, "Unexpected eligible visit population")
    return eligible, {"eligible_by_split": split_counts, "exclusive_outcomes": dict(source["first_exclusion"].value_counts().iter_rows()),
                      "quarantined_runs": len(crossing), "visits": int(sum(split_counts.values()))}


def query_population(updates, successors, family):
    """Count every causal qualifying (issue, run, occurrence) independently."""
    starts = updates["state_start"].to_numpy().astype(np.int64)
    until = updates["active_until"].to_numpy().astype(np.int64)
    if family == "hourly_joint":
        first = (np.maximum(starts, BOUNDS["train"][0]) + 59) // 60
        stop = (until + 59) // 60
        issues = np.maximum(stop - first, 0)
    else:
        issues = (starts >= BOUNDS["train"][0]) & (starts < until)
    horizons = dict(successors.group_by("matched_schedule_source_row").len().iter_rows())
    counts = np.fromiter((horizons.get(row, 0) for row in updates["matched_schedule_source_row"]), dtype=np.int64,
                         count=len(updates))
    return int(issues @ counts)


def audit_forecasts(release, eligible, events, updates, successors, all_views, runs):
    stats, target_sets, hourly_matches = {}, {}, None
    keys = ["candidate_run_id", "target_schedule_row"]
    prior = events.lazy().select("candidate_run_id", pl.col("schedule_row").alias("target_schedule_row"),
                                pl.col("event_minute").alias("known_minute"))
    truth = (eligible.lazy().select("candidate_run_id", pl.col("matched_schedule_source_row").alias("target_schedule_row"),
                                   pl.col("source_row_number").alias("truth_row"), pl.col("split").alias("truth_split"),
                                   pl.col("station_code").alias("truth_station"), "actual_minute", "scheduled_minute",
                                   pl.col("arrival_delay_minutes").alias("truth_arrival"), pl.col("departure_delay_minutes").alias("truth_departure"))
             .join(all_views.lazy().select(pl.col("source_row_number").alias("truth_row"), pl.col("source_row_id").alias("truth_id"),
                                           pl.col("valid_reported_departure_label").alias("truth_dep_valid")),
                   on="truth_row", validate="1:1"))
    for family, expected in FAMILIES.items():
        issue = release.scan("task4", f"supervision/{family}_train_queries.parquet")
        label = release.scan("task4", f"supervision/{family}_train_supervision.parquet")
        state = (updates.lazy().join(runs.lazy().select("run_index", "candidate_run_id"), on="run_index", validate="m:1")
                 .select("update_index", pl.col("run_index").alias("state_run"), pl.col("candidate_run_id").alias("state_run_id"),
                         pl.col("service_index").alias("state_service"),
                         pl.col("source_row_number").alias("state_source"), "state_start", "active_until", "origin_minute",
                         pl.col("matched_schedule_source_row").alias("state_visit")))
        inspected = (issue.join(state, on="update_index", how="left", validate="m:1")
                     .join(successors.lazy(), on=["matched_schedule_source_row", "station_step"], how="left", validate="m:1")
                     .select(
                         pl.len().alias("rows"), pl.struct(["cutoff_minute", "run_index", "station_step"]).n_unique().alias("keys"),
                         ((pl.col("state_run") != pl.col("run_index")) | (pl.col("state_service") != pl.col("service_index"))
                          | (pl.col("state_source") != pl.col("latest_source_row_number"))
                          | (pl.col("state_visit") != pl.col("matched_schedule_source_row"))
                          | (pl.col("cutoff_minute") < pl.col("state_start")) | (pl.col("cutoff_minute") >= pl.col("active_until"))
                          | ((pl.col("cutoff_minute") % 60 != 0) if family == "hourly_joint" else
                             (pl.col("cutoff_minute") != pl.col("state_start")))
                          | (partition("cutoff_minute") != pl.col("split")) | ~pl.col("split").is_in(SUPERVISED)
                          | (pl.col("target_schedule_row") != pl.col("next_row")) | (pl.col("target_station_code") != pl.col("next_station"))
                          | (pl.col("target_station_index") != pl.col("next_station_index"))
                          | ~minutes("conditional_scheduled_target_time").eq_missing(pl.col("origin_minute") + pl.col("next_offset"))
                          | ~pl.col("scheduled_lead_minutes").eq_missing(pl.col("origin_minute") + pl.col("next_offset") - pl.col("cutoff_minute"))
                          | ~pl.col("scheduled_dwell_minutes").eq_missing(pl.col("next_dwell"))
                          | (pl.col("candidate_run_id") != pl.col("state_run_id"))
                          | (pl.col("train_number") != pl.col("next_train"))
                          | (pl.col("family") != family) | (minutes("prediction_cutoff") != pl.col("cutoff_minute"))
                          | pl.col("next_row").is_null() | pl.col("state_source").is_null()).sum().alias("bad"),
                     ).collect().row(0, named=True))
        check(inspected["rows"] == inspected["keys"] == query_population(updates, successors, family) == expected[0],
              f"{family}: query population differs from independent occurrence expansion")
        check(inspected["bad"] == 0, f"{family}: {inspected['bad']} causal query/route/cutoff mismatches")

        attached = (issue.select("sample_id", "run_index", "candidate_run_id", "train_number", "cutoff_minute", "split",
                                 "target_schedule_row", "target_station_code", "station_step", "scheduled_lead_minutes")
                    .join(label, on="sample_id", validate="1:1")
                    .join(truth, on=keys, how="left", validate="m:1")
                    .join(prior, on=keys, how="left", validate="m:1")
                    .with_columns(
                        pl.when(pl.col("known_minute") < pl.col("cutoff_minute")).then(pl.lit("already_observed"))
                        .when(pl.col("truth_row").is_null()).then(pl.lit("no_eligible_exact_visit"))
                        .when(pl.col("truth_split") != pl.col("split")).then(pl.lit("different_split"))
                        .when(pl.col("actual_minute") <= pl.col("cutoff_minute")).then(pl.lit("target_at_or_before_issue"))
                        .otherwise(pl.lit("eligible")).alias("expected_outcome"),
                        ((pl.col("known_minute").is_null() | (pl.col("known_minute") >= pl.col("cutoff_minute")))
                         & pl.col("truth_row").is_not_null() & (pl.col("truth_split") == pl.col("split"))
                         & (pl.col("actual_minute") > pl.col("cutoff_minute"))).fill_null(False).alias("should_supervise")))
        diff = (attached.select(pl.len().alias("rows"), pl.col("target_available").sum().alias("supervised"),
                               pl.col("source_row_number").drop_nulls().n_unique().alias("unique_targets"),
                               (pl.col("should_supervise") != pl.col("target_available")).sum().alias("mask_bad"),
                               (pl.col("expected_outcome") != pl.col("supervision_outcome")).sum().alias("exclusion_bad"),
                               (pl.col("target_available") & (
                                   ~pl.col("source_row_number").eq_missing(pl.col("truth_row"))
                                   | ~pl.col("source_row_id").eq_missing(pl.col("truth_id"))
                                   | ~pl.col("target_station_code").eq_missing(pl.col("truth_station"))
                                   | ~pl.col("departure_delay_minutes").eq_missing(pl.col("truth_departure"))
                                   | ~pl.col("valid_reported_departure_label").eq_missing(pl.col("truth_dep_valid"))
                                   | ~pl.col("independent_departure_provenance").eq_missing(False)
                                   | ~pl.col("arrival_delay_minutes").eq_missing(pl.col("truth_arrival"))
                                   | ~pl.col("severe_delay").eq_missing((pl.col("truth_arrival") >= 60).cast(pl.Int8))
                                   | ~minutes("candidate_reported_actual_arrival").eq_missing(pl.col("actual_minute"))
                                   | ~pl.col("realized_lead_minutes").eq_missing(pl.col("actual_minute") - pl.col("cutoff_minute"))
                                   | ~pl.col("candidate_actual_hour").eq_missing(pl.col("actual_minute") // 60)
                                   | ~pl.col("candidate_scheduled_hour").eq_missing(pl.col("scheduled_minute") // 60))).sum().alias("label_bad"),
                               (~pl.col("target_available") & pl.any_horizontal(
                                   pl.col("source_row_number", "arrival_delay_minutes", "departure_delay_minutes",
                                          "severe_delay", "candidate_reported_actual_arrival", "realized_lead_minutes").is_not_null()
                               )).sum().alias("masked_labels_present")).collect().row(0, named=True))
        check(tuple(diff[k] for k in ("rows", "supervised", "unique_targets")) == expected and
              not any(diff[k] for k in ("mask_bad", "label_bad", "masked_labels_present", "exclusion_bad")),
              f"{family}: independent exact target join failed: {diff}")
        labels_resolved = attached.filter("target_available").select(
            "sample_id", "source_row_number", "arrival_delay_minutes", "target_station_code", "cutoff_minute", "split",
            "candidate_actual_hour", "candidate_scheduled_hour",
        ).collect()
        check(labels_resolved.group_by("source_row_number").agg(pl.col("split").n_unique().alias("n")).filter(pl.col("n") > 1).is_empty(),
              f"{family}: source visit appears in more than one supervised split")
        target_sets[family] = labels_resolved.select("source_row_number", "split").unique()
        if family == "hourly_joint":
            hourly_matches = labels_resolved
        breakdown = (issue.join(label, on="sample_id").group_by("split", "station_step").agg(
            pl.len().alias("queries"), pl.col("target_available").sum().alias("supervised"),
            (~pl.col("target_available")).sum().alias("missing_supervision"),
            pl.col("source_row_number").drop_nulls().n_unique().alias("unique_visits"),
            pl.col("run_index").n_unique().alias("issued_runs"),
            pl.col("run_index").filter(pl.col("target_available")).n_unique().alias("supervised_runs"),
            (pl.col("severe_delay") == 1).sum().alias("severe"),
            (pl.col("scheduled_lead_minutes") < 0).sum().alias("overdue"),
            *(pl.col("realized_lead_minutes").quantile(q, interpolation="linear").alias(f"lead_p{int(100*q)}")
              for q in (.05, .5, .95, .99)),
        ).sort("split", "station_step").collect().to_dicts())
        repetition = (labels_resolved.group_by("split", "source_row_number").len()
                      .group_by("split", "len").agg(pl.len().alias("visits")).sort("split", "len").to_dicts())
        stats[family] = diff | {"breakdown": breakdown, "queries_per_visit": repetition,
                                "first_outcomes": dict(release.read("task4", f"supervision/{family}_train_supervision.parquet",
                                                                   ["supervision_outcome"])["supervision_outcome"].value_counts().iter_rows())}
    overlap = target_sets["hourly_joint"].join(target_sets["event_driven"], on="source_row_number", suffix="_other")
    check(overlap.filter(pl.col("split") != pl.col("split_other")).is_empty(), "Forecast families disagree on target split")
    stats["overlap"] = {
        "shared_visits": overlap.height,
        "union_visits": sum(frame.height for frame in target_sets.values()) - overlap.height,
        "same_split_overlap": dict(overlap["split"].value_counts().iter_rows()),
    }
    return stats, hourly_matches


def expected_station_index():
    rows = []
    for split in SUPERVISED:
        left, right = BOUNDS[split]
        for cutoff in range(left, right, 60):
            for h in (1, 2, 3):
                start = cutoff + (h - 1) * 60
                if start + 60 <= right:
                    rows.append((split, cutoff // 60, h, start // 60, ORIGIN + timedelta(minutes=cutoff),
                                 ORIGIN + timedelta(minutes=start), ORIGIN + timedelta(minutes=start + 60)))
    return pl.DataFrame(rows, schema=["split", "cutoff_hour", "horizon_hours", "target_hour", "prediction_cutoff",
                                     "target_interval_start", "target_interval_end"], orient="row")


def close_numeric(actual, expected, name):
    left, right = actual[name], expected[name]
    check(left.is_null().equals(right.is_null()) and
          np.allclose(left.to_numpy(), right.to_numpy(), rtol=0, atol=TOL, equal_nan=True), f"{name}: numeric values differ")


def audit_stations_and_hierarchy(release, eligible, supervised):
    intervals = expected_station_index()
    for stage, key in (("task3", "station_target_intervals"), ("task4", "supervision/station_forecast_index.parquet")):
        stored = release.read(stage, key)
        equal_frame(stored.select(intervals.columns).sort("cutoff_hour", "horizon_hours"), intervals, f"{stage} station split intervals")
    membership = release.read("task3", "hierarchical_target_membership")
    published = release.read("task4", "supervision/hierarchical_alignment.parquet")
    matches = release.read("task4", "supervision/hierarchical_matches.parquet")
    details = {}
    for view, time, artifact, counts in (
        ("actual", "actual_minute", "station_prediction_targets", (1540923, 649804, 188225, 702894)),
        ("scheduled", "scheduled_minute", "station_targets_scheduled_sensitivity", (1542449, 499171, 203553, 839725)),
    ):
        source = eligible.select("station_code", "split", (pl.col(time) // 60).cast(pl.Int16).alias("target_hour"),
                                 "source_row_number", "arrival_delay_minutes", pl.lit(view).alias("view"))
        domains = source.group_by(GROUP).agg(pl.len().cast(pl.Int32).alias("eligible_observation_count"),
                                             pl.col("arrival_delay_minutes").sum().cast(pl.Int64).alias("target_delay_sum_minutes"))
        truth = domains.with_columns((pl.col("target_delay_sum_minutes") / pl.col("eligible_observation_count")).alias("target_mean_minutes"))
        stored = release.read("task3", artifact).with_columns(pl.lit(view).alias("view")).sort(GROUP)
        exact = truth.sort(GROUP)
        equal_frame(stored.select(exact.drop("target_mean_minutes").columns), exact.drop("target_mean_minutes"), f"{view} station target sums")
        close_numeric(stored, exact, "target_mean_minutes")
        check(stored["target_available"].all(), f"{view} sparse station table has false target rows")
        cols = ["view", "station_code", "split", "target_hour", "source_row_number"]
        order = ["station_code", "target_hour", "source_row_number"]
        equal_frame(membership.filter(pl.col("view") == view).select(cols).sort(order), source.select(cols).sort(order), f"{view} Task 3 source membership")

        expected_matches = (supervised.join(source.select(*cols), on=["source_row_number", "split"], how="inner")
                            .filter(pl.col("target_station_code") == pl.col("station_code"))
                            .with_columns((pl.col("cutoff_minute") // 60).cast(pl.Int16).alias("cutoff_hour"))
                            .with_columns((pl.col("target_hour") - pl.col("cutoff_hour") + 1).cast(pl.Int8).alias("horizon_hours"))
                            .filter(pl.col("horizon_hours").is_between(1, 3))
                            .join(intervals.select("split", "cutoff_hour", "horizon_hours", "target_hour"),
                                  on=["split", "cutoff_hour", "horizon_hours", "target_hour"], how="semi")
                            .select(*ALIGN, "sample_id", "source_row_number", "arrival_delay_minutes"))
        sort = [*ALIGN, "source_row_number", "sample_id"]
        stored_matches = matches.filter(pl.col("view") == view).select(expected_matches.columns).sort(sort)
        equal_frame(stored_matches, expected_matches.sort(sort), f"{view} exact hierarchical visit membership")
        joined = expected_matches.group_by(ALIGN).agg(
            pl.col("source_row_number").n_unique().cast(pl.Int32).alias("matched_unique_visit_count"),
            pl.len().cast(pl.Int32).alias("matched_query_count"),
            pl.col("arrival_delay_minutes").sum().cast(pl.Int64).alias("matched_delay_sum_minutes"),
        )
        check(joined["matched_unique_visit_count"].equals(joined["matched_query_count"]), "Duplicate hierarchical source visit")
        audited = (truth.join(intervals, on=["split", "target_hour"]).join(joined, on=ALIGN, how="left")
                   .with_columns(pl.col("matched_query_count", "matched_unique_visit_count").fill_null(0))
                   .with_columns((pl.col("eligible_observation_count") - pl.col("matched_unique_visit_count")).alias("unmatched_visit_count"),
                                 (pl.col("matched_unique_visit_count") / pl.col("eligible_observation_count")).alias("coverage_ratio"),
                                 (pl.col("matched_unique_visit_count") == pl.col("eligible_observation_count")).alias("full_cohort_alignment"),
                                 pl.col("matched_unique_visit_count").is_between(1, pl.col("eligible_observation_count") - 1).alias("partial_cohort_alignment"),
                                 (pl.col("matched_delay_sum_minutes") / pl.col("matched_unique_visit_count")).alias("matched_subset_mean_minutes")).sort(ALIGN))
        stored_group = published.filter(pl.col("view") == view).sort(ALIGN)
        floats = ["target_mean_minutes", "coverage_ratio", "matched_subset_mean_minutes"]
        equal_frame(stored_group.select(audited.drop(floats).columns), audited.drop(floats), f"{view} hierarchical cohort metadata")
        for name in floats:
            close_numeric(stored_group, audited, name)
        complete = audited.filter("full_cohort_alignment")
        check(complete["matched_delay_sum_minutes"].equals(complete["target_delay_sum_minutes"]), f"{view} full group sum differs")
        totals = (audited.height, complete.height, audited["partial_cohort_alignment"].sum(), audited.filter(pl.col("matched_query_count") == 0).height)
        check(totals == counts, f"{view} hierarchical populations differ: {totals}")
        breakdown = (audited.with_columns(pl.when(pl.col("eligible_observation_count") == 1).then(pl.lit("singleton"))
                                          .otherwise(pl.lit("multi_visit")).alias("group_size"))
                     .group_by("split", "horizon_hours", "group_size").agg(
                         pl.len().alias("groups"), pl.col("full_cohort_alignment").sum().alias("complete"),
                         pl.col("partial_cohort_alignment").sum().alias("partial"),
                         (pl.col("matched_query_count") == 0).sum().alias("unmatched"),
                         pl.col("coverage_ratio").mean().alias("mean_coverage"),
                     ).sort("split", "horizon_hours", "group_size").to_dicts())
        unique_full = (complete.select(*GROUP, "eligible_observation_count").unique())
        availability = (audited.group_by("split", "horizon_hours").agg(pl.len().alias("available"),
                        pl.col("station_code").n_unique().alias("stations"))
                        .join(intervals.group_by("split", "horizon_hours").len().rename({"len": "cutoffs"}), on=["split", "horizon_hours"])
                        .with_columns((pl.col("cutoffs") * 4735 - pl.col("available")).alias("missing")).sort("split", "horizon_hours"))
        details[view] = {
            "valid_station_horizon_rows": totals[0], "complete": totals[1], "partial": totals[2], "unmatched": totals[3],
            "underlying_station_hours": truth.height, "underlying_full_alignment_hours": unique_full.height,
            "underlying_full_multi_visit_hours": unique_full.filter(pl.col("eligible_observation_count") > 1).height,
            "full_underlying_by_split": unique_full.group_by("split").agg(pl.len().alias("hours"),
                (pl.col("eligible_observation_count") > 1).sum().alias("multi_visit")).sort("split").to_dicts(),
            "station_coverage": truth["station_code"].n_unique(),
            "group_size_distribution": dict(truth["eligible_observation_count"].value_counts().sort("eligible_observation_count").iter_rows()),
            "underlying_delay_quantiles_minutes": [truth["target_mean_minutes"].quantile(q) for q in (0, .5, .95, .99, 1)],
            "availability": availability.to_dicts(), "coverage_by_split_horizon_and_size": breakdown,
        }
    return {"views": details, "station_cutoff_horizon_keys": intervals.height, "purged_cross_boundary": 552 * 3 - intervals.height,
            "station_mean_tolerance_minutes": TOL}
