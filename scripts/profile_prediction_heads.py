"""Bounded CPU validation of issued forecasts and separately retrieved targets."""

import argparse
import gc
import json
from pathlib import Path
import platform
import sys

import torch
import torch_geometric
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.profile_hierarchical_fusion import parallel_visits
from scripts.profile_spatial_encoder import MINIMUM_AVAILABLE_BYTES, MemoryGuard, available_memory
from scripts.profile_spatial_temporal_fusion import gradient_evidence, timed
from scripts.validate_learning_environment import GRAPH_DIRECTORY, graph_evidence, measure, memory_status, reconcile_graph, statistics
from src.data_preparation.preprocessing import process_peak_rss
from src.graph_construction.graph_loader import GraphLoader
from src.learning.data.batching import GraphSample, batch_samples
from src.learning.data.device_utils import cpu_profile
from src.learning.data.forecast_inputs import ForecastIssuer, batch_issued_forecasts
from src.learning.data.supervision_adapter import SupervisionAdapter
from src.learning.data.tensor_adapter import TensorAdapter
from src.learning.models.dhstgn import DHSTGN
from src.learning.models.query_representation import SCHEDULED, scheduled_edge_rows
from src.learning.models.temporal_history import HistoryPreparer
from src.validation.release import check


CASES = {0: "hourly_joint", 26: "event_driven", 11580: "hourly_joint", 11880: "hourly_joint", 14821: "event_driven"}
BATCH_MINUTES = (26, 11580)


def load_current(loader, adapter, minute):
    raw = loader.get_graph_snapshot(minute, CASES[minute])
    current = adapter.convert(raw)
    reconcile_graph(adapter, raw, current)
    return current


def retrieve_targets(loader, issued):
    horizons = tuple(sorted(set(issued.station["horizon_hours"].tolist())))
    labels = SupervisionAdapter(loader).retrieve(issued.train_queries, horizons=horizons, hierarchy=False)
    train = labels.train
    check(torch.equal(train["sample_id"], issued.train["sample_id"]), "Train supervision alignment differs")
    if labels.station is None:
        check(not len(issued.station), "Station targets are missing from a station issue")
        station_delay = torch.empty(0)
        station_mask = torch.empty(0, dtype=torch.bool)
    else:
        station = labels.station
        actual = torch.tensor([view == "actual" for view in station.metadata["view"]], dtype=torch.bool)
        check(all(torch.equal(station[key][actual], issued.station[key])
                  for key in ("station_index", "horizon_hours", "target_hour")), "Station supervision alignment differs")
        station_delay, station_mask = station["target_mean_minutes"][actual], station["target_available"][actual]
    return train["arrival_delay_minutes"], train["arrival_mask"], station_delay, station_mask, train["departure_mask"]


def likelihood(heads, targets):
    train, train_mask, station, station_mask, _ = targets
    return (heads.arrival.reported_log_likelihood(train, train_mask),
            heads.station.station_log_likelihood(station, station_mask))


def validate_summaries(heads, issued):
    n, m = len(issued.train), len(issued.station)
    check(heads.arrival.mu.shape == heads.severe.logit.shape == (n,) and heads.station.mu.shape == (m,),
          "Forecast head row dimensions differ")
    check(heads.departure.distribution is heads.arrival and not heads.departure.additional_dwell.any(),
          "Reported departure does not reuse arrival")
    check(heads.departure.reported_departure_label_available is None, "Prediction used label availability")
    summary = heads.summarize()
    for moments in (summary.arrival_latent, summary.station_latent):
        check(torch.isfinite(moments.mean).all() and torch.isfinite(moments.variance).all()
              and (moments.variance >= 0).all(), "Invalid forecast moments")
    for interval in (summary.arrival_reported_interval, summary.station_interval):
        check(torch.isfinite(interval.upper).all() and (interval.lower >= 0).all()
              and (interval.lower <= interval.median).all() and (interval.median <= interval.upper).all(),
              "Invalid nominal forecast interval")
    for probability in (heads.arrival.p, heads.station.p, heads.severe.probability, heads.severe.arrival_probability):
        check(torch.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all(),
              "Forecast probability exceeds its support")
    timing = heads.departure.candidate_timing(summary.arrival_reported_interval.median.double())
    check(not bool((timing.etd_valid & timing.terminal).any()), "Terminal row received a candidate ETD")
    check(torch.equal(timing.candidate_etd[timing.etd_valid],
                      (timing.departure_delay + heads.departure.schedule.departure)[timing.etd_valid]),
          "Departure timing arithmetic disagrees on the candidate clock")
    return {"train_forecasts": n, "station_forecasts": m, "candidate_eta_rows": int(timing.eta_valid.sum()),
            "candidate_etd_rows": int(timing.etd_valid.sum()), "terminal_rows": int(timing.terminal.sum()),
            "shared_departure_distribution": True}


def profile_forward(model, inputs, history, issued, targets, repeats):
    with torch.inference_mode():
        enriched = model.encoder(inputs, history)
        reps = model.queries(enriched, inputs, issued)
        head = model.predict_queries(inputs, issued, reps)
        evidence = validate_summaries(head, issued)
        loss = likelihood(head, targets)
        check(all(torch.isfinite(row).all() for row in loss), "Non-finite real target likelihood")
        full = model(inputs, history, issued)
        for part in ("arrival", "station"):
            torch.testing.assert_close(getattr(full.heads, part).mu, getattr(head, part).mu, atol=3e-6, rtol=3e-5)
        del full, loss
        times = {
            "query_representation": measure(lambda: model.queries(enriched, inputs, issued), repeats),
            "heads": measure(lambda: model.predict_queries(inputs, issued, reps), repeats),
            "distribution_summary": measure(head.summarize, repeats),
            "likelihood_calculation": measure(lambda: likelihood(head, targets), repeats),
            "full_model_inference": measure(lambda: model(inputs, history, issued), repeats),
        }
    return evidence | {"timing": times}


def profile_backward(model, inputs, history, issued, targets, repeats):
    forward_ms, backward_ms = [], []
    for index in range(repeats + 1):
        model.zero_grad(set_to_none=True)
        forecast, forward_time = timed(lambda: model(inputs, history, issued))
        heads = forecast.heads
        a, s = likelihood(heads, targets)
        check(torch.isfinite(a).all() and torch.isfinite(s).all(), "Non-finite real target likelihood")
        objective = -(a.sum() / max(1, a.numel()) + s.sum() / max(1, s.numel()))
        # An explicit severe-logit diagnostic exercises its head without a training objective.
        objective = objective + heads.severe.logit.square().sum() / max(1, heads.severe.logit.numel())
        _, backward_time = timed(objective.backward)
        if index == 0:
            spatial = model.encoder.spatial_temporal.spatial
            groups = {"arrival": model.heads.arrival, "station": model.heads.station, "severe": model.heads.severe,
                      "train_query": model.queries.train_mlp, "station_query": model.queries.station_mlp,
                      "departure": model.heads.departure, "shared_input": spatial.input_representation,
                      "shared_edges": spatial.edge_encoder, "spatial": spatial.layers,
                      "temporal": model.encoder.spatial_temporal.temporal,
                      "spatial_temporal_fusion": model.encoder.spatial_temporal.fusion,
                      "bottom_up": model.encoder.hierarchy.bottom_up, "top_down": model.encoder.hierarchy.top_down}
            evidence = {name: gradient_evidence(list(module.parameters())) for name, module in groups.items()}
            required = []
            if a.numel():
                required += ["arrival", "severe", "train_query", "shared_input", "shared_edges", "spatial",
                             "temporal", "spatial_temporal_fusion", "bottom_up", "top_down"]
            if s.numel():
                required += ["station", "station_query"]
            check(all(evidence[name]["nonzero_tensors"] > 0 for name in required), "A valid forecast path had no gradient")
            check(evidence["departure"]["parameter_tensors"] == 0, "Reported departure registered parameters")
        else:
            forward_ms.append(forward_time)
            backward_ms.append(backward_time)
        del forecast, heads, a, s, objective
    return {"full_model_autograd_forward": statistics(forward_ms), "full_model_backward": statistics(backward_ms),
            "gradients": evidence, "diagnostic": "real likelihoods and synthetic severe logit" if len(issued.train)
            else "zero-gradient empty-query diagnostic"}


def profile_batch(model, samples, repeats):
    inputs, histories, forecasts = zip(*samples, strict=True)
    batch = batch_samples([GraphSample(graph, issued.train_queries) for graph, issued in zip(inputs, forecasts, strict=True)])
    issued = batch_issued_forecasts(batch, forecasts)
    with torch.inference_mode():
        individual = [model(g, h, q).heads for g, h, q in samples]
        joint = model(batch, histories, issued).heads
        for part in ("arrival", "station"):
            for parameter in ("zero_logit", "mu", "sigma"):
                torch.testing.assert_close(getattr(getattr(joint, part), parameter),
                                           torch.cat([getattr(getattr(item, part), parameter) for item in individual]),
                                           atol=5e-6, rtol=4e-5)
        for field in ("logit", "arrival_probability"):
            torch.testing.assert_close(getattr(joint.severe, field),
                                       torch.cat([getattr(item.severe, field) for item in individual]),
                                       atol=5e-6, rtol=4e-5)
        evidence = validate_summaries(joint, issued)
        return evidence | {"matches_separate_inference": True,
                           "full_model_inference": measure(lambda: model(batch, histories, issued), repeats)}


def profile(args, result):
    result["environment"]["initial_available_bytes"] = available_memory("prediction profile initialization")
    config = cpu_profile(ROOT)
    check(config["device"] == "cpu" and config["dtype"] == "float32"
          and config["torch_num_threads"] == 4 and config["dataloader_num_workers"] == 0,
          "The accepted CPU resource profile differs")
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    label = "forecast batch" if args.batch else f"forecast cutoff {args.cutoff} {args.phase}"
    result["available_bytes_before_graph_load"] = available_memory(label)
    design = yaml.safe_load((ROOT / "configs/model_design.yaml").read_text(encoding="utf-8"))
    loader = GraphLoader(GRAPH_DIRECTORY, ROOT)
    adapter = TensorAdapter.from_loader(loader)
    preparer = HistoryPreparer(loader, adapter.contract, design)
    issuer = ForecastIssuer(loader)
    samples, prep = [], []
    for minute in result["cutoffs"]:
        current, load_ms = timed(lambda: load_current(loader, adapter, minute))
        history, history_ms = timed(lambda: preparer.prepare(current))
        issued, issue_ms = timed(lambda: issuer.issue(current))
        prep.append({"cutoff_minute": minute, "graph_load_and_validation": statistics([load_ms]),
                     "history_preparation": statistics([history_ms]), "query_issuance": statistics([issue_ms])})
        samples.append((current, history, issued))
    result["preparation"] = prep
    if not args.batch:
        targets, retrieval_ms = timed(lambda: retrieve_targets(loader, samples[0][2]))
        result["supervision_retrieval"] = statistics([retrieval_ms])
        result["eligible_targets"] = {"arrival": int(targets[1].sum()), "station_actual": int(targets[3].sum()),
                                      "reported_departure": int(targets[4].sum())}
    model = DHSTGN(adapter.contract, design).eval()
    registered = [p for _, p in model.named_parameters(remove_duplicate=False) if p.requires_grad]
    check(len({id(p) for p in registered}) == len(registered) and sum(p.numel() for p in registered) == 2171943,
          "Integrated unique parameter inventory differs")
    loader._station_cache.cache_clear()
    del loader, adapter, preparer, issuer
    gc.collect()
    result["available_bytes_before_model_execution"] = memory_status()[1]
    result["graphs"] = []
    for current, history, issued in samples:
        ids = scheduled_edge_rows(current.graph, issued.train)
        visits = parallel_visits(current.graph)["scheduled_to_visit"]
        selected = {int(current.graph[SCHEDULED].scheduled_visit_id[i]) for i in ids.tolist()}
        if current.identity.cutoff_minute == 11880:
            check(any(set(group["scheduled_visit_ids_in_edge_order"]) <= selected for group in visits),
                  "Parallel scheduled visits did not remain separate issued queries")
        result["graphs"].append(graph_evidence(current) | {
            "train_queries": len(issued.train), "station_queries": len(issued.station),
            "parallel_scheduled_visits": visits, "scheduled_occurrences_reconciled": len(ids),
        })
    if args.batch:
        result.update(profile_batch(model, samples, args.repeats))
    elif args.phase == "backward":
        result.update(profile_backward(model, *samples[0], targets, args.repeats))
    else:
        result.update(profile_forward(model, *samples[0], targets, args.repeats))
    result["status"] = "passed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--cutoff", type=int, choices=CASES)
    modes.add_argument("--batch", action="store_true")
    parser.add_argument("--phase", choices=("forward", "backward"), default="forward")
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch and args.phase != "forward":
        parser.error("Independent batching profiles inference")
    result = {"cutoffs": list(BATCH_MINUTES if args.batch else (args.cutoff,)),
              "phase": "batch" if args.batch else args.phase,
              "environment": {"device": "cpu", "precision": "FP32", "torch_threads": 4, "loader_workers": 0,
                              "minimum_available_bytes": MINIMUM_AVAILABLE_BYTES, "python": platform.python_version(),
                              "pytorch": torch.__version__, "pyg": torch_geometric.__version__}}
    try:
        profile(args, result)
    except MemoryGuard as error:
        result.update(status="blocked_by_memory_guard", blocked_condition=str(error))
    result["peak_process_working_set_bytes"] = process_peak_rss()
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{result['phase']} {result['cutoffs']}: {result.get('blocked_condition', 'passed')}")
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    sys.exit(main())
