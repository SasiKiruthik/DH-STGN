"""Compare causal expiration policies using only training exposure and outcomes."""

from collections import Counter

import numpy as np
import polars as pl

from src.data_preparation.feature_validation import require

from .train_run_state import schedule_lookups, state_intervals


def exposures(start, stop, left, right):
    """Count live intervals for every cutoff in a bounded minute replay."""
    start, stop = np.maximum(start, left), np.minimum(stop, right)
    valid = start < stop
    daily = (np.bincount(start[valid] - left, minlength=right - left + 1)
             - np.bincount(stop[valid] - left, minlength=right - left + 1))
    return np.cumsum(daily[:-1])


def hourly_repetitions(start, stop):
    return np.maximum((stop + 59) // 60 - (start + 59) // 60, 0)


def counts_summary(values):
    return {
        "cutoffs": int(values.size),
        "min": int(values.min()), "max": int(values.max()), "mean": float(values.mean()),
        "p50": float(np.quantile(values, .5)), "p95": float(np.quantile(values, .95)),
    }


def expiration_limits(events, next_schedule, config):
    tests = {"terminal_only": np.full(len(events), np.iinfo(np.int32).max, dtype=np.int64)}
    for limit in config["fixed_caps_minutes"]:
        tests[f"age_{limit}m"] = events + limit + 1
    rules = config["schedule_aware"]
    minimum = events + rules["minimum_cap_minutes"]
    maximum = events + rules["maximum_cap_minutes"]
    grace = next_schedule + rules["next_scheduled_grace_minutes"]
    tests["next_schedule_with_bounded_grace"] = np.clip(np.where(np.isfinite(grace), grace, minimum), minimum, maximum).astype(np.int64) + 1
    return tests


def attach_training_outcomes(queries, targets, events, grid):
    key = ["candidate_run_id", "target_schedule_row"]
    outcomes = (targets.filter(pl.col("target_candidate_eligible") & (pl.col("split") == "train"))
                .select("candidate_run_id", pl.col("matched_schedule_source_row").alias("target_schedule_row"),
                        pl.col("source_row_number").alias("target_source_row"),
                        grid.minutes("candidate_reported_actual_arrival").alias("target_actual_minute"), "severe_delay"))
    require(outcomes.select(key).n_unique() == outcomes.height, "Ambiguous Task 3 training visit occurrence")
    prior = events.select("candidate_run_id", pl.col("matched_schedule_source_row").alias("target_schedule_row"),
                          pl.col("event_minute").alias("_history_target_minute"))
    return (queries.join(outcomes, on=key, how="left", validate="m:1", maintain_order="left")
            .join(prior, on=key, how="left", validate="m:1", maintain_order="left")
            .with_columns(pl.when(pl.col("target_actual_minute").is_not_null())
                          .then(pl.min_horizontal("target_actual_minute", pl.col("_history_target_minute") + 1))
                          .alias("supervision_end")))


def forecast_counts(queries, state_limits, train_start, train_end):
    indices = queries["state_id"].to_numpy()
    ends = state_limits[indices]
    start = np.maximum(queries["state_start"].to_numpy(), train_start)
    actual = queries["supervision_end"].fill_null(-1).to_numpy()
    horizon = queries["station_step"].to_numpy()
    outcome = queries["target_source_row"].fill_null(-1).to_numpy()
    hourly = hourly_repetitions(start, ends)
    hourly_labelled = hourly_repetitions(start, np.minimum(ends, actual))
    event_start = queries["state_start"].to_numpy()
    event = (event_start >= train_start) & (event_start < train_end) & (ends > event_start)
    event_labelled = event & (actual > event_start)
    metrics = {}
    matched = {}
    for name, total, labelled in (("hourly_joint", hourly, hourly_labelled), ("event_driven", event, event_labelled)):
        ids = np.unique(outcome[labelled > 0])
        require(not np.any(ids < 0), "Invalid diagnostic label")
        by_step = {str(h): {"queries": int(total[horizon == h].sum()), "supervised": int(labelled[horizon == h].sum())}
                   for h in (1, 2, 3)}
        metrics[name] = {"queries": int(total.sum()), "supervised": int(labelled.sum()),
                         "unavailable_queries": int(total.sum()) - int(labelled.sum()), "unique_target_visits": int(ids.size),
                         "by_scheduled_step": by_step}
        matched[name] = ids
    return metrics, matched


def compare_policies(events, routes, targets, grid, config):
    start, end = grid.ends[:2]
    events = events.filter(pl.col("event_minute") < end)
    states, evidence = state_intervals(events, routes, end)
    queries = schedule_lookups(states, routes, [1, 2, 3])
    next_visit = queries.filter(pl.col("station_step") == 1).select("state_id", "target_scheduled_minute")
    next_minute = states.select("state_id").join(next_visit, on="state_id", how="left",
                                                validate="1:1", maintain_order="left")["target_scheduled_minute"].to_numpy()
    labelled = attach_training_outcomes(queries, targets, events, grid)
    cutoff_minutes = np.unique(events["event_minute"].to_numpy() + 1)
    cutoff_minutes = cutoff_minutes[(cutoff_minutes >= start) & (cutoff_minutes < end)]
    hours = np.arange(start, end, 60)
    state_start, full_end, last = (states[name].to_numpy() for name in ("state_start", "state_end", "event_minute"))
    threshold = config["comparison_age_minutes"]
    result, baseline_ids = {}, {}
    resumed = (states.select("candidate_run_id", "state_start")
               .with_columns(pl.col("state_start").shift(-1).over("candidate_run_id").alias("_next"))["_next"].to_numpy())
    for name, expiration in expiration_limits(last, next_minute, config).items():
        ends = np.minimum(full_end, expiration)
        counts = exposures(state_start, ends, start, end)
        older = exposures(np.maximum(state_start, last + threshold + 1), ends, start, end)
        metrics, matched = forecast_counts(labelled, ends, start, end)
        if name == "terminal_only":
            baseline_ids = matched
        for family, measure in metrics.items():
            measure["unique_target_coverage_vs_terminal_only"] = len(matched[family]) / len(baseline_ids[family])
        expirations = (expiration < full_end) & (expiration >= start) & (expiration < end)
        result[name] = {
            "active_hourly": counts_summary(counts[hours - start]),
            "active_event_cutoffs": counts_summary(counts[cutoff_minutes - start]),
            "age_above_diagnostic_threshold_hourly": counts_summary(older[hours - start]),
            "age_above_diagnostic_threshold_event_cutoffs": counts_summary(older[cutoff_minutes - start]),
            "expiration_transitions_in_training": int(expirations.sum()),
            "expired_intervals_followed_by_observed_nonterminal_reactivation": int((expirations & np.isfinite(resumed) & (resumed < end)).sum()),
            "forecast_coverage": metrics,
        }
    train = evidence.filter(pl.col("event_minute").is_between(start, end - 1))
    summary = train.group_by("candidate_run_id").agg(
        pl.col("_terminal_minute").is_not_null().any().alias("terminal_available_by_train_end"))
    remaining = Counter({"with_terminal": summary["terminal_available_by_train_end"].sum(),
                         "without_terminal": summary.height - summary["terminal_available_by_train_end"].sum()})
    return {
        "training_hours": int(hours.size), "training_event_cutoffs": int(cutoff_minutes.size),
        "training_event_rows": train.height, "context_event_rows": events.height - train.height,
        "training_runs_with_events": summary.height, "observed_terminal_support_at_train_end": dict(remaining),
        "post_terminal_conflicting_training_events": train.filter(pl.col("event_minute") > pl.col("_terminal_minute")).height,
        "diagnostic_age_minutes": threshold, "policy_results": result,
    }
