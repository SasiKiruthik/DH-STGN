"""Independently recount frozen Task 13 coverage and population denominators."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.profile_multitask_objectives import load_inventory
from scripts.validate_learning_environment import GRAPH_DIRECTORY
from src.graph_construction.graph_validation import feature_path
from src.learning.losses.multitask_loss import MultitaskLoss, ObjectiveSettings
from src.learning.losses.supervision_alignment import align_observations, gather_cohorts
from src.learning.losses.training_weights import FAMILIES
from src.validation.release import check, json_read


def coverage_and_weights(inventory):
    sidecars = GRAPH_DIRECTORY / "supervision"
    cohorts = pl.scan_parquet(sidecars / "hierarchical_alignment.parquet")
    members = pl.scan_parquet(sidecars / "hierarchical_matches.parquet")
    intervals = pl.scan_parquet(sidecars / "station_forecast_index.parquet")
    fields = ["split", "horizon_hours", "view"]
    complete = pl.col("full_cohort_alignment")
    matched = pl.col("matched_unique_visit_count")
    full = pl.col("full_station_target_member_count")
    coverage = cohorts.group_by(fields).agg(
        pl.len().alias("available_station"), complete.sum().alias("complete"),
        pl.col("partial_cohort_alignment").sum().alias("partial"), (matched == 0).sum().alias("unmatched"),
        (full == 1).sum().alias("singleton_available"), (full > 1).sum().alias("multiple_available"),
        (complete & (full == 1)).sum().alias("singleton_complete"), (complete & (full > 1)).sum().alias("multiple_complete"),
        ((matched > 0) & (matched < full) & (full == 1)).sum().alias("singleton_partial"),
        ((matched > 0) & (matched < full) & (full > 1)).sum().alias("multiple_partial"),
        ((matched == 0) & (full == 1)).sum().alias("singleton_unmatched"),
        ((matched == 0) & (full > 1)).sum().alias("multiple_unmatched"),
        matched.sum().alias("matched_memberships"), full.sum().alias("realized_memberships"),
    )
    matched_counts = members.group_by(fields).agg(pl.len().alias("member_rows"),
                                                   pl.col("source_row_number").n_unique().alias("unique_matched_visits"))
    by_split = coverage.join(matched_counts, on=fields, how="left").sort(fields).collect()
    all_targets = []
    folder = ROOT / "data/preprocessed/rstgcn_v1"
    manifest = json_read(folder / "feature_manifest.json")
    population_check = {}
    for view, table in (("actual", "station_prediction_targets"), ("scheduled", "station_targets_scheduled_sensitivity")):
        targets = pl.scan_parquet(feature_path(folder, manifest, table)).filter("target_available")
        expanded = intervals.join(targets, on=["split", "target_hour"])
        all_targets.append(expanded.group_by("split", "horizon_hours").len().with_columns(pl.lit(view).alias("view")))
        complete_training = cohorts.filter((pl.col("split") == "train") & (pl.col("view") == view) & complete)
        for task, population in (("station", expanded.filter(pl.col("split") == "train")), ("hierarchy", complete_training)):
            population_check[task, view] = population.select(pl.len(), pl.struct("station_code", "target_hour").n_unique()).collect().row(0)
    expected = pl.concat(all_targets).collect().sort(fields)
    check(by_split.select(fields).equals(expected.select(fields)) and by_split["available_station"].equals(expected["len"]),
          "Frozen available station counts do not reconcile to coverage")
    check(by_split.height == 18, "Missing view, horizon or chronological split coverage")
    for row in by_split.to_dicts():
        check(row["available_station"] == row["complete"] + row["partial"] + row["unmatched"]
              and row["complete"] == row["singleton_complete"] + row["multiple_complete"]
              and row["matched_memberships"] == row["member_rows"], "Frozen cohort or member accounting differs")
    for family in FAMILIES:
        queries = pl.scan_parquet(sidecars / f"{family}_train_queries.parquet").filter(pl.col("split") == "train")
        labels = pl.scan_parquet(sidecars / f"{family}_train_supervision.parquet").filter("target_available")
        joined = labels.select("sample_id", "source_row_number", "severe_delay").join(queries.select("sample_id"), on="sample_id")
        for objective, population in (("arrival", joined), ("severe", joined.filter(pl.col("severe_delay").is_in([0, 1])))):
            population_check[objective, family] = population.select(pl.len(), pl.col("source_row_number").n_unique()).collect().row(0)
    independently_counted = {}
    for key, (issues, distinct) in population_check.items():
        actual = inventory.strata[key]
        check((issues, distinct) == (actual.issue_count, actual.denominator), f"Independent inventory differs for {key}")
        independently_counted["/".join(key)] = {"eligible_issues": issues, "distinct_eligible_keys": distinct}
    return {"coverage": by_split.to_dicts(), "independent_weight_population_recount": independently_counted}


def validate_real_lookups(paths, inventory):
    """Compare each real lookup against counts obtained directly from source sidecars."""
    sidecars = GRAPH_DIRECTORY / "supervision"
    cases = {}
    for path in paths:
        current, _, issued, labels, _, _, release_sha = torch.load(path, weights_only=False, map_location="cpu")
        check(release_sha == inventory.release_manifest_sha256, "Diagnostic input belongs to a different release")
        family = current.identity.family
        cutoff = current.identity.cutoff_minute
        keys_by_view = cases[cutoff] = {}
        for view in ("actual", "scheduled"):
            aligned = align_observations(issued, labels, "cpu", view)
            groups = gather_cohorts(issued, labels, aligned, "cpu", view)
            weights = MultitaskLoss(inventory, ObjectiveSettings(station_view=view)).weights(issued, aligned, groups)
            keys_by_view[view] = {
                ("arrival", family): (aligned.arrival.source_keys, weights["arrival", family][1]),
                ("severe", family): (aligned.severe.source_keys, weights["severe", family][1]),
                ("station", view): (aligned.station.source_keys, weights["station", view][1]),
                ("hierarchy", view): (groups.source_keys, weights["hierarchy", view][1]),
            }
    entries = {key for views in cases.values() for parts in views.values() for key in parts}
    evidence = {cutoff: {view: {} for view in views} for cutoff, views in cases.items()}
    for task, stratum in sorted(entries):
        key = task, stratum
        selected = [(cutoff, view, *parts[key]) for cutoff, views in cases.items()
                    for view, parts in views.items() if key in parts]
        values = np.concatenate([keys for _, _, keys, _ in selected])
        lookup_keys = list({tuple(map(int, k)) for k in values})
        reference = {}
        if lookup_keys:
            if task in ("arrival", "severe"):
                cols = ["source_row_number"]
                queries = pl.scan_parquet(sidecars / f"{stratum}_train_queries.parquet").filter(pl.col("split") == "train")
                labels = pl.scan_parquet(sidecars / f"{stratum}_train_supervision.parquet").filter("target_available")
                if task == "severe":
                    labels = labels.filter(pl.col("severe_delay").is_in([0, 1]))
                population = labels.join(queries.select("sample_id"), on="sample_id")
            else:
                cols = ["station_index", "target_hour"]
                # Coverage separately reconciles these issued rows against the station targets.
                population = pl.scan_parquet(sidecars / "hierarchical_alignment.parquet").filter(
                    (pl.col("split") == "train") & (pl.col("view") == stratum) & pl.col("target_available"))
                if task == "hierarchy":
                    population = population.filter("full_cohort_alignment")
                stations = pl.scan_parquet(GRAPH_DIRECTORY / "static/station_nodes.parquet").select("station_code", "station_index")
                population = population.join(stations, on="station_code")
            schema = population.collect_schema()
            requested = pl.DataFrame(lookup_keys, schema={name: schema[name] for name in cols}, orient="row")
            counts = population.select(*cols).join(requested.lazy(), on=cols).group_by(*cols).len().collect()
            reference = {tuple(row[:-1]): row[-1] for row in counts.iter_rows()}
        for cutoff, view, keys, weights in selected:
            expected = np.asarray([1. / reference[tuple(k)] for k in keys])
            check(np.array_equal(expected, weights.numpy()), f"Independent {task}/{stratum} row weights differ at {cutoff}")
            evidence[cutoff][view][f"{task}/{stratum}"] = {"checked_rows": len(keys), "sum": float(expected.sum())}
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", action="append", type=Path, default=[],
                        help="Trusted local diagnostic file created by the profile script. Repeat for each cutoff.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    inventory = load_inventory(args.inventory)
    result = coverage_and_weights(inventory)
    result["independent_real_weight_lookups"] = validate_real_lookups(args.prepared, inventory)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Reconciled 18 coverage strata and eight objective-specific weight populations.")


if __name__ == "__main__":
    main()
