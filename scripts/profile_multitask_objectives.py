"""Run bounded read-only CPU diagnostics for the Task 13 objective."""

import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.profile_prediction_heads import CASES, load_current
from scripts.profile_spatial_encoder import MINIMUM_AVAILABLE_BYTES, MemoryGuard, available_memory
from scripts.profile_spatial_temporal_fusion import timed
from scripts.validate_learning_environment import GRAPH_DIRECTORY, statistics
from src.data_preparation.preprocessing import process_peak_rss
from src.graph_construction.graph_loader import GraphLoader
from src.learning.data.device_utils import cpu_profile
from src.learning.data.forecast_inputs import ForecastIssuer
from src.learning.data.input_validation import FrozenContract
from src.learning.data.supervision_adapter import SupervisionAdapter
from src.learning.data.tensor_adapter import TensorAdapter
from src.learning.losses.multitask_loss import MultitaskLoss, ObjectiveSettings
from src.learning.losses.normalization import SampledCutoffs
from src.learning.losses.task_objectives import arrival_nll, severe_objectives, station_nll
from src.learning.losses.training_weights import Multiplicities, TrainingWeights, build_training_weights
from src.learning.models.dhstgn import DHSTGN
from src.learning.models.temporal_history import HistoryPreparer
from src.validation.release import check, sha


def save_inventory(path, inventory):
    summary = json.dumps(inventory.summary())
    cutoffs = {f"cutoffs/{name}": np.asarray(sorted(values)) for name, values in inventory.cutoffs.items()}
    arrays = {f"{'/'.join(key)}/{name}": getattr(entry, name) for key, entry in inventory.strata.items()
              for name in ("keys", "counts")}
    np.savez(path, summary=summary, **cutoffs, **arrays)


def load_inventory(path):
    with np.load(path, allow_pickle=False) as cache:
        summary = json.loads(cache["summary"].item())
        cutoffs = {family: cache[f"cutoffs/{family}"] for family in summary["cutoffs"]}
        weights = {tuple(stratum.split("/")): Multiplicities(cache[f"{stratum}/keys"], cache[f"{stratum}/counts"],
                   info["issues"], info["denominator"]) for stratum, info in summary["strata"].items()}
    inventory = TrainingWeights(weights, cutoffs, sha(ROOT / "configs/data_layer_release.json"))
    check(inventory.summary() == summary, "Diagnostic inventory does not match the release and fingerprint")
    return inventory


def gradient_norm(gradients):
    gradients = [g for g in gradients if g is not None]
    check(all(torch.isfinite(g).all() for g in gradients), "Nonfinite gradient in Task 13 diagnostic")
    return sum(float(g.detach().double().square().sum()) for g in gradients) ** .5


def gradient_groups(model):
    upstream = model.encoder.spatial_temporal
    return {"arrival": model.heads.arrival, "station": model.heads.station, "severe": model.heads.severe,
            "departure": model.heads.departure, "shared_input": upstream.spatial.input_representation,
            "edges": upstream.spatial.edge_encoder, "spatial": upstream.spatial.layers,
            "temporal": upstream.temporal, "fusion": upstream.fusion,
            "bottom_up": model.encoder.hierarchy.bottom_up, "top_down": model.encoder.hierarchy.top_down}


def horizon_gradients(model, result, cohorts, terms, weights, settings, epoch):
    modules = {"shared_fusion": model.encoder.spatial_temporal.fusion, "arrival": model.heads.arrival,
               "station": model.heads.station}
    params = [tuple(module.parameters()) for module in modules.values()]
    groups = [p for subset in params for p in subset]
    scale = result.scales["hierarchy", settings.station_view]
    coefficient = settings.coefficients(epoch)["hierarchy"]
    evidence = {}
    diagnostic_losses = {
        f"hierarchy_h{horizon}": (terms.combined() * weights)[cohorts.horizons == horizon].sum() * scale
        for horizon in (1, 2, 3)
    }
    diagnostic_losses.update({name: result.normalized[name] for name in ("arrival", "station")})
    for name, loss in diagnostic_losses.items():
        gradients = torch.autograd.grad(loss, groups, retain_graph=True, allow_unused=True)
        offset = 0
        norms = {}
        for module, subset in zip(modules, params, strict=True):
            norms[module] = gradient_norm(gradients[offset:offset + len(subset)])
            offset += len(subset)
        evidence[name] = {"unweighted_norm": norms,
                          "objective_weighted_norm": {key: value * coefficient for key, value in norms.items()}
                          if name.startswith("hierarchy_") else norms}
    return evidence


def _cohort_diagnostics(cohorts, terms, weights, counts):
    def summarize(keep):
        selected = weights[keep]
        denominator = float(selected.sum())

        def average(values):
            return float((values[keep].detach() * selected).sum()) / denominator if denominator else None

        return {"eligible": int(keep.sum()), "weighted_denominator": denominator,
                "mean_huber": average(terms.mean_loss), "log_variance_huber": average(terms.variance_loss),
                "combined": average(terms.combined()), "mean_discrepancy_minutes": average(terms.mean_difference),
                "absolute_mean_discrepancy_minutes": average(terms.mean_difference.abs()),
                "absolute_log_variance_discrepancy": average(terms.log_variance_difference.abs()),
                "variance_discrepancy_minutes_squared": average(terms.variance_difference),
                "absolute_variance_discrepancy_minutes_squared": average(terms.variance_difference.abs())}

    return {"by_horizon": {h: summarize(cohorts.horizons == h) | {"coverage": counts[h]}
                           for h in (1, 2, 3)},
            "singleton": summarize(cohorts.counts == 1), "multi_visit": summarize(cohorts.counts > 1)}


def reconcile(loader, issued, labels, inventory):
    """Recount from frozen loader frames independently of the objective alignment."""
    identity = issued.identities[0]
    queries = loader.get_train_forecast_queries(identity.cutoff_minute, identity.family)
    train = loader.get_train_supervision(queries["sample_id"].to_list()).filter("target_available")
    check(queries.height == len(issued.train) and train.height == int(labels.train["arrival_mask"].sum())
          == int(labels.train["severe_mask"].sum()), "Frozen issued train or label counts differ")
    counts = {"issued_train": queries.height, "arrival": train.height, "severe": train.height,
              "unique_eligible_visits": train["source_row_number"].n_unique(),
              "issued_station": len(issued.station), "reported_departure": int(labels.train["departure_mask"].sum())}
    by_view = {name: {} for name in ("actual", "scheduled")}
    for horizon in (1, 2, 3) if labels.groups is not None else ():
        tables = loader.get_hierarchical_alignment(identity.cutoff_minute, horizon)
        for view in by_view:
            groups = tables["cohorts"].filter(pl.col("view") == view)
            members = tables["matches"].filter(pl.col("view") == view)
            complete = groups.filter("full_cohort_alignment")
            by_view[view][horizon] = {"available_station": groups.height, "complete": complete.height,
                "partial": int(groups["partial_cohort_alignment"].sum()),
                "unmatched": int((groups["matched_unique_visit_count"] == 0).sum()),
                "matched_memberships": members.height, "unique_matched_visits": members["source_row_number"].n_unique(),
                "singleton_complete": int((complete["full_station_target_member_count"] == 1).sum()),
                "multi_visit_complete": int((complete["full_station_target_member_count"] > 1).sum())}
    counts["by_view"] = by_view
    if train.height:
        ids = train["source_row_number"].to_numpy()
        ref = dict(zip(inventory.strata["arrival", identity.family].keys, inventory.strata["arrival", identity.family].counts))
        counts["independent_arrival_weight_sum"] = sum(1. / ref[visit] for visit in ids)
    return counts


def profile(args, result):
    check(cpu_profile(ROOT)["torch_num_threads"] == 4, "Unexpected Task 6 CPU profile")
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    result["available_before_inventory"] = available_memory("Task 13 inventory")
    if args.construct_inventory:
        samples = []
        fingerprints = []
        for _ in range(args.repeats):
            current, elapsed = timed(lambda: build_training_weights(ROOT, GRAPH_DIRECTORY))
            samples.append(elapsed)
            fingerprints.append(current.fingerprint)
        check(len(set(fingerprints)) == 1, "Reconstructed inventories are nondeterministic")
        save_inventory(args.inventory, current)
        result.update({"weight_construction": statistics(samples), "inventory": current.summary()})
        return

    inventory = load_inventory(args.inventory)
    result["available_before_graph_load"] = available_memory("Task 13 frozen graph loading")
    design = yaml.safe_load((ROOT / "configs/model_design.yaml").read_text(encoding="utf-8"))
    training = yaml.safe_load((ROOT / "configs/training_initial.yaml").read_text(encoding="utf-8"))
    loss = MultitaskLoss(inventory, ObjectiveSettings.from_config(design, training))
    if args.prepared is not None and not args.prepare_only:
        # This is a short-lived file produced by --prepare-only in the same local diagnostic.
        prepared = torch.load(args.prepared, weights_only=False, map_location="cpu")
        current, history, issued, labels, prep, reconciliation, release_sha = prepared
        check(current.identity.cutoff_minute == args.cutoff and release_sha == inventory.release_manifest_sha256,
              "Prepared diagnostic graph or release differs")
    else:
        current, history, issued, labels, prep, reconciliation = prepare(args, inventory, design)
        if args.prepare_only:
            torch.save((current, history, issued, labels, prep, reconciliation, inventory.release_manifest_sha256),
                       args.prepared)
    result.update({"preparation": prep, "reconciliation": reconciliation})
    if args.prepare_only:
        return
    contract = FrozenContract.read(ROOT)
    check(current.contract_sha256 == contract.source_sha256 and history.contract_sha256 == contract.source_sha256,
          "Prepared graph or history does not use the frozen contract")
    model = DHSTGN(contract, design).eval()
    registered = list(model.named_parameters(remove_duplicate=False))
    count = sum(p.numel() for _, p in registered if p.requires_grad)
    check(count == 2171943 and len(registered) == len({id(p) for _, p in registered})
          and not tuple(model.heads.departure.parameters()), "Model or inactive dwell parameter inventory differs")
    result["unique_trainable_parameters"] = count
    gc.collect()
    result["available_before_execution"] = available_memory("Task 13 full-model execution")
    _execute(args, result, model, loss, current, history, issued, labels)


def prepare(args, inventory, design):
    loader = GraphLoader(GRAPH_DIRECTORY, ROOT)
    adapter = TensorAdapter.from_loader(loader)
    preparer = HistoryPreparer(loader, adapter.contract, design)
    issuer = ForecastIssuer(loader)
    current, load_ms = timed(lambda: load_current(loader, adapter, args.cutoff))
    history, history_ms = timed(lambda: preparer.prepare(current))
    issued, issue_ms = timed(lambda: issuer.issue(current))
    horizons = tuple(sorted(set(issued.station["horizon_hours"].tolist())))
    labels, retrieve_ms = timed(lambda: SupervisionAdapter(loader).retrieve(issued.train_queries, horizons=horizons))
    prep = {key: statistics([value]) for key, value in
            (("graph_load", load_ms), ("history_preparation", history_ms), ("query_issuance", issue_ms),
             ("supervision_retrieval", retrieve_ms))}
    reconciliation = reconcile(loader, issued, labels, inventory)
    loader._station_cache.cache_clear()
    return current, history, issued, labels, prep, reconciliation


def _execute(args, result, model, loss, current, history, issued, labels):
    counts = SampledCutoffs(int(current.identity.family == "hourly_joint" and current.identity.split == "train"),
                           int(current.identity.family == "event_driven" and current.identity.split == "train"))
    def compute(pred, stage):
        aligned = stage("supervision_alignment", lambda: loss.align(pred, labels, counts))
        cohorts = stage("hierarchy_member_gathering", lambda: loss.cohorts(pred, labels, aligned))
        weights = stage("training_weight_lookup", lambda: loss.weights(issued, aligned, cohorts))
        heads = pred.heads
        arrival = stage("arrival_likelihood", lambda: arrival_nll(heads.arrival, aligned.arrival.prediction_rows,
                                                                 aligned.arrival.targets))
        station = stage("station_likelihood", lambda: station_nll(heads.station, aligned.station.prediction_rows,
                                                                 aligned.station.targets))
        severe = stage("severe_bce_and_agreement", lambda: severe_objectives(heads.severe, aligned.severe.prediction_rows,
                                                                           aligned.severe.targets))
        moments = stage("latent_moments_and_sparse_aggregation", lambda: loss.hierarchy_moments(heads, cohorts))
        terms = stage("hierarchy_loss", lambda: loss.hierarchy_terms(*moments))
        output = stage("weighted_reduction_and_global_normalization",
                       lambda: loss.reduce(heads, (arrival, station, *severe), weights, terms, args.epoch, counts))
        return output, weights, cohorts, terms

    timings = {}
    for iteration in range(args.repeats + 1):
        available_memory("Task 13 full-model sample")
        model.zero_grad(set_to_none=True)

        def stage(name, call):
            value, elapsed = timed(call)
            if iteration:
                timings.setdefault(name, []).append(elapsed)
            return value

        pred = stage("model_autograd_forward", lambda: model(current, history, issued))
        output, weights, cohorts, terms = stage("objective_forward", lambda: compute(pred, stage))
        check(torch.isfinite(output.total), "Task 13 combined objective is nonfinite")
        if not iteration:
            _diagnostics(args, result, model, loss, output, weights, cohorts, terms, pred)
        stage("model_and_objective_backward", output.total.backward)
        if not iteration:
            result["gradient_norms"] = {name: gradient_norm(p.grad for p in module.parameters())
                                        for name, module in gradient_groups(model).items()}
            if result["reconciliation"]["arrival"]:
                needed = ("arrival", "severe", "shared_input", "edges", "spatial", "temporal", "fusion", "bottom_up", "top_down")
                if current.identity.family == "hourly_joint":
                    needed += ("station",)
                check(all(result["gradient_norms"][name] > 0 for name in needed), "Expected gradient route is zero")
            else:
                check(not any(result["gradient_norms"].values()), "Empty context produces a nonzero gradient")
        del pred, output, weights, cohorts, terms
    result["timing"] = {name: statistics(samples) for name, samples in timings.items()}


def _diagnostics(args, result, model, loss, output, weights, cohorts, terms, pred):
    summarize = lambda values: {"/".join(key): float(value) for key, value in values.items()}
    result.update({"loss": float(output.total.detach()), "normalized": {key: float(value.detach())
                   for key, value in output.normalized.items()}, "weighted": {key: float(value.detach())
                   for key, value in output.weighted.items()}, "denominators": summarize(output.denominators),
                   "numerators": summarize({key: value.detach() for key, value in output.numerators.items()}),
                   "counts": summarize(output.valid_counts), "scales": summarize(output.scales),
                   "hierarchy_coefficient": loss.settings.coefficients(args.epoch)["hierarchy"]})
    view = loss.settings.station_view
    cohort_weights = weights["hierarchy", view][1]
    counts = result["reconciliation"]["by_view"][view]
    if not counts:
        check(not len(cohort_weights) and not len(weights["station", view][1]), "Empty case has station or hierarchy labels")
        return
    check(len(cohort_weights) == sum(count["complete"] for count in counts.values())
          and len(weights["station", view][1]) == sum(count["available_station"] for count in counts.values()),
          "Frozen actual-hour coverage differs from target alignment")
    result["hierarchy"] = _cohort_diagnostics(cohorts, terms, cohort_weights, counts)
    result["rho_sensitivity"] = {}
    with torch.no_grad():
        for rho in (0., .1, .3, .5, 1.):
            sensitivity = MultitaskLoss(loss.inventory, replace(loss.settings, rho=rho))
            alternative = sensitivity.hierarchy_terms(*sensitivity.hierarchy_moments(pred.heads, cohorts))
            result["rho_sensitivity"][rho] = {
                "weighted_loss": float((alternative.combined() * cohort_weights).sum() / cohort_weights.sum()),
                "groups": len(cohorts.counts)}
    if args.horizon_gradients:
        result["gradient_diagnostics"] = horizon_gradients(model, output, cohorts, terms, cohort_weights,
                                                           loss.settings, args.epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--construct-inventory", action="store_true")
    mode.add_argument("--cutoff", type=int, choices=CASES)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=3, choices=range(1, 6))
    parser.add_argument("--epoch", type=int, default=8)
    parser.add_argument("--horizon-gradients", action="store_true")
    parser.add_argument("--prepared", type=Path, help="Trusted local temporary artifact created by --prepare-only")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.prepare_only and (args.cutoff is None or args.prepared is None):
        parser.error("--prepare-only requires --cutoff and --prepared")
    result = {"cutoff": args.cutoff, "epoch": args.epoch, "memory_guard_bytes": MINIMUM_AVAILABLE_BYTES}
    try:
        profile(args, result)
        result["status"] = "passed"
    except MemoryGuard as error:
        result.update({"status": "blocked", "reason": str(error)})
    finally:
        result["peak_working_set_bytes"] = process_peak_rss()
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("status", "cutoff", "peak_working_set_bytes")} | (
        {"reason": result["reason"]} if "reason" in result else {})))


if __name__ == "__main__":
    main()
