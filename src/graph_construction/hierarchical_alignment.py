"""Exact station-target membership joins, separate from input relations."""

import polars as pl

from src.data_preparation.feature_validation import require


KEY = ["view", "split", "cutoff_hour", "horizon_hours", "target_hour", "station_code"]


def alignment(queries, labels, intervals, members, station_targets):
    trusted = (queries.filter(pl.col("family") == "hourly_joint")
               .select("sample_id", "split", pl.col("target_station_code").alias("station_code"),
                       (pl.col("cutoff_minute") // 60).cast(pl.Int16).alias("cutoff_hour"))
               .join(labels.filter("target_available").select("sample_id", "source_row_number", "arrival_delay_minutes"), on="sample_id"))
    match = (trusted.join(members, on=["split", "station_code", "source_row_number"])
             .join(intervals.select("split", "cutoff_hour", "horizon_hours", "target_hour"),
                   on=["split", "cutoff_hour", "target_hour"]).select(*KEY, "sample_id", "source_row_number", "arrival_delay_minutes"))
    reduced = match.group_by(KEY).agg(
        pl.len().cast(pl.Int32).alias("matched_query_count"),
        pl.col("source_row_number").n_unique().cast(pl.Int32).alias("matched_unique_visit_count"),
        pl.col("arrival_delay_minutes").sum().cast(pl.Int64).alias("matched_delay_sum_minutes"),
    )
    full = (station_targets.join(intervals.select("split", "cutoff_hour", "horizon_hours", "target_hour", "prediction_cutoff",
                                                 "target_interval_start", "target_interval_end"), on=["split", "target_hour"])
            .join(reduced, on=KEY, how="left")
            .with_columns(pl.col("matched_query_count", "matched_unique_visit_count").fill_null(0),
                          pl.col("eligible_observation_count").alias("full_station_target_member_count"))
            .with_columns(
                (pl.col("full_station_target_member_count") - pl.col("matched_unique_visit_count")).alias("unmatched_visit_count"),
                (pl.col("matched_unique_visit_count") / pl.col("full_station_target_member_count")).alias("coverage_ratio"),
                (pl.col("matched_unique_visit_count") == pl.col("full_station_target_member_count")).alias("full_cohort_alignment"),
                (pl.col("matched_unique_visit_count") > 0).and_(pl.col("matched_unique_visit_count")
                 < pl.col("full_station_target_member_count")).alias("partial_cohort_alignment"),
                pl.when(pl.col("matched_unique_visit_count") > 0)
                .then(pl.col("matched_delay_sum_minutes") / pl.col("matched_unique_visit_count")).alias("matched_subset_mean_minutes"),
            ))
    return full.sort(KEY), match.sort([*KEY, "source_row_number", "sample_id"])


def reconcile_alignment(frame, matches):
    wrong = frame.filter(
        (pl.col("matched_query_count") != pl.col("matched_unique_visit_count"))
        | (pl.col("unmatched_visit_count") < 0)
        | (pl.col("full_cohort_alignment") & (pl.col("matched_delay_sum_minutes") != pl.col("target_delay_sum_minutes")))
        | (pl.col("partial_cohort_alignment") & pl.col("full_cohort_alignment"))).select(pl.len()).collect().item()
    require(wrong == 0, "Hierarchical cohort reconciliation differs")
    by_view = (frame.group_by("view").agg(
        pl.len().alias("station_horizon_targets"), pl.col("full_cohort_alignment").sum().alias("complete"),
        pl.col("partial_cohort_alignment").sum().alias("partial"),
        (pl.col("matched_unique_visit_count") == 0).sum().alias("unmatched"),
        pl.col("full_station_target_member_count").sum().alias("all_memberships"),
        pl.col("matched_unique_visit_count").sum().alias("matched_memberships"),
        pl.col("coverage_ratio").mean().round(12).alias("mean_coverage_ratio"),
    ).sort("view").collect().to_dicts())
    primary = next(row for row in by_view if row["view"] == "actual")
    require(primary["station_horizon_targets"] == 1540923, "Primary station-horizon cohort changed")
    require(matches.select(pl.len()).collect().item() == sum(row["matched_memberships"] for row in by_view), "Match count differs")
    by_split = (frame.group_by("view", "split", "horizon_hours").agg(pl.len().alias("station_horizon_targets"),
                 pl.col("full_cohort_alignment").sum().alias("complete"), pl.col("partial_cohort_alignment").sum().alias("partial"),
                 (pl.col("matched_unique_visit_count") == 0).sum().alias("unmatched")).sort("view", "split", "horizon_hours")
                .collect().to_dicts())
    return {"views": by_view, "by_split_and_horizon": by_split}
