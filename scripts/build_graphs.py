"""Run the Task 4 diagnostic or build the approved graph release."""

import argparse
import importlib.util
import json
import logging
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import polars as pl
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_preparation.chronological_splitting import Grid
from src.data_preparation.feature_validation import require
from src.data_preparation.preprocessing import process_peak_rss
from src.data_preparation.preprocessing_reporting import table
from src.data_preparation.train_features import HISTORY_COLUMNS, history_events
from src.graph_construction.expiration_diagnostic import compare_policies
from src.graph_construction.graph_build import production
from src.graph_construction.graph_reporting import reports
from src.graph_construction.graph_validation import feature_path, verify_graph_inputs
from src.graph_construction.static_graph import route_templates, service_index, station_connectivity


def render(result):
    static, evidence = result["static_validation"], result["training_only_expiration_diagnostic"]
    rows = evidence["policy_results"]
    lines = [
        "# DH-STGN Task 4 graph construction review", "",
        "The static graph and training-only expiration sensitivity were validated. Production graph publication is pending "
        "approval of the stale-run policy. The release lacks a verified observation roster, cancellation records and physical "
        "completion times. These diagnostics quantify graph exposure and coverage of eligible retrospective labels.", "",
        "## Input integrity and static graph", "",
        f"Verified all five raw files, four Task 2 Parquet files, 14 Task 3 Parquet files, both prior release manifests "
        f"and the architecture before and after the diagnostic. Git baseline `{result['git_commit']}`.", "",
        *table(("Static check", "Result"), static.items()),
        "PyTorch and PyTorch Geometric availability is reported in JSON. Framework-independent validation uses Polars, "
        "NumPy, PyArrow and SciPy. [Graph design and field availability](./graph_specification.md)", "",
        "## Training-only roster replay", "",
        f"Replayed {evidence['training_hours']} hourly cutoffs and {evidence['training_event_cutoffs']:,} distinct event-driven "
        f"cutoffs. {evidence['training_runs_with_events']:,} candidate runs had eligible training events. "
        f"{evidence['observed_terminal_support_at_train_end']['without_terminal']:,} of these runs had no eligible terminal "
        "evidence before the training boundary. This count includes right-censored runs.", "",
        "Context initialized the state stream. Training outcomes were joined only after defining the next three scheduled "
        "occurrence queries. The event-driven coverage column issues queries for the updated runs. Its active counts include "
        "all causally active runs. Fixed caps compare observation age inclusively. The schedule-aware policy clips its expiration "
        "to 2–12 hours after the last eligible observation and includes a 60-minute grace after the next candidate scheduled stop. "
        "If that stop lacks a candidate time, it uses the two-hour cap.", "",
        *table(("Policy", "Mean hourly active", "P95 hourly active", "Max hourly active", "Mean event-cutoff active",
                "Mean hourly age >2 h", "Expired state intervals", "Observed reactivations"), (
            (name, f"{item['active_hourly']['mean']:,.1f}", f"{item['active_hourly']['p95']:,.1f}",
             f"{item['active_hourly']['max']:,}", f"{item['active_event_cutoffs']['mean']:,.1f}",
             f"{item['age_above_diagnostic_threshold_hourly']['mean']:,.1f}", f"{item['expiration_transitions_in_training']:,}",
             f"{item['expired_intervals_followed_by_observed_nonterminal_reactivation']:,}") for name, item in rows.items()
        )),
        *table(("Policy", "Hourly queries", "Hourly supervised queries", "Unique hourly visits",
                "Unique hourly coverage vs terminal-only", "Event-driven supervised queries"), (
            (name, f"{hourly['queries']:,}", f"{hourly['supervised']:,}", f"{hourly['unique_target_visits']:,}",
             f"{100 * hourly['unique_target_coverage_vs_terminal_only']:.3f}%",
             f"{item['forecast_coverage']['event_driven']['supervised']:,}")
            for name, item in rows.items() for hourly in (item["forecast_coverage"]["hourly_joint"],)
        )),
        "These are training replay opportunities and observed-label coverage checks. Repeated predictions of a visit count "
        "separately as queries. The missing-label count and station-step breakouts are available in JSON. The terminal-only "
        "policy is a reference for comparing roster exposure. No completion, cancellation or physical activity class was inferred "
        "from observation age. The grace and cap values are diagnostic candidates.", "",
        "## Publication gate", "",
        "The diagnostic was reproduced in two independent replays. The graph roster configuration retains a null production "
        "expiration value. Full relation builds, feature fitting, validation and test sample generation, hierarchical alignment "
        "and production loader checks remain pending this policy decision.", "",
        f"Diagnostic and integrity elapsed time was {result['diagnostic_wall_seconds']:.3f} s. "
        f"Peak process memory was {result['process_peak_rss_bytes'] / 2**20:.2f} MiB.", "",
    ]
    return "\n".join(lines)


def diagnostic(config):
    started = perf_counter()
    feature_dir, manifest, fit, before = verify_graph_inputs(ROOT, config)
    feature = lambda name: pl.read_parquet(feature_path(feature_dir, manifest, name))
    task2 = ROOT / "data/interim/rstgcn_v1"
    schedules = pl.read_parquet(task2 / "train_schedules.parquet")
    observations = pl.read_parquet(task2 / "train_observations.parquet", columns=HISTORY_COLUMNS)
    stations, edges, components = station_connectivity(feature("spatial_features"), feature("topology_features"))
    services = service_index(observations, schedules, fit["tables"]["train_features"]["categories"]["train_number"])
    routes = route_templates(schedules, feature("route_features"), services, stations)
    require((stations.height, edges.height, components, services.height, routes.height) == (4735, 18672, [4727, 6, 2], 3892, 85055),
            "Static release inventory does not match")
    grid = Grid.from_config(config)
    targets = (pl.scan_parquet(feature_path(feature_dir, manifest, "train_prediction_targets"))
               .filter(pl.col("target_candidate_eligible") & (pl.col("split") == "train"))
               .select("target_candidate_eligible", "split", "source_row_number", "candidate_run_id",
                       "matched_schedule_source_row", "candidate_reported_actual_arrival", "severe_delay").collect())
    times, replays = [], []
    for index in (1, 2):
        replay_started = perf_counter()
        print(f"Training expiration replay {index} of 2", flush=True)
        events = history_events(observations, routes, grid, "arrival")
        replays.append(compare_policies(events, routes, targets, grid, config["expiration_diagnostic"]))
        times.append(round(perf_counter() - replay_started, 3))
    require(replays[0] == replays[1], "Training expiration replay is nondeterministic")
    _, _, _, after = verify_graph_inputs(ROOT, config)
    require(before == after, "Graph inputs changed during the diagnostic")
    static = {
        "station_nodes": stations.height, "released_topology_records": edges["source_row_number"].n_unique(),
        "directed_connectivity_edges": edges.height, "component_sizes": components,
        "nonpositive_distance_connectivity_records": edges.filter(~pl.col("valid_topology_distance")).height // 2,
        "train_service_ids": services.height, "leading_zero_service_ids": services["train_number"].str.starts_with("0").sum(),
        "train_services_with_unknown_frozen_category": services.filter(pl.col("frozen_train_category") == 0).height,
        "schedule_visit_occurrences": routes.height, "literal_NAN_mapped": "NAN" in stations["station_code"],
        "TMA_observations_unmapped": observations.filter((pl.col("station_code") == "TMA") & ~pl.col("station_mapped")).height,
    }
    max_active = max(item["active_event_cutoffs"]["max"] for item in replays[0]["policy_results"].values())
    return {
        "status": "awaiting_expiration_policy_approval", "production_graph_published": False,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "configuration": config, "inputs_before": before, "inputs_after": after, "static_validation": static,
        "training_only_expiration_diagnostic": replays[0],
        "retrospective_only": True, "diagnostic_rerun_equal": True, "replay_seconds": times,
        "diagnostic_wall_seconds": round(perf_counter() - started, 3), "process_peak_rss_bytes": process_peak_rss(),
        "largest_training_event_roster": max_active,
        "directed_edge_bound_at_largest_training_event_roster": 18672 + 24 * max_active,
        "optional_dependencies_available": {pkg: importlib.util.find_spec(pkg) is not None for pkg in ("torch", "torch_geometric")},
    }


def run_tests():
    arguments = ["-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    process = subprocess.run([sys.executable, *arguments], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    output = (process.stdout + process.stderr).strip()
    print(output, flush=True)
    process.check_returncode()
    return {"command": "python " + " ".join(arguments), "exit_code": process.returncode, "output": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose-expiration", action="store_true", help="Run training replay without publishing production graphs.")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "configs/graph_construction.yaml").read_text(encoding="utf-8"))
    if not args.diagnose_expiration:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
        result = production(ROOT, config, run_tests)
        reports(ROOT, result)
        print(f"Published {config['graph_version']} after two matching stages and all acceptance gates.")
        return
    result = diagnostic(config)
    audit = ROOT / "reports/data_audit"
    paths = [audit / f"graph_construction_report.{kind}" for kind in ("json", "md")]
    require(not any(path.exists() for path in paths), "Graph review report already exists")
    content = [json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n", render(result)]
    for path, body in zip(paths, content, strict=True):
        with path.open("x", encoding="utf-8") as stream:
            stream.write(body)
    print(f"Static validation and {result['training_only_expiration_diagnostic']['training_hours']} training cutoffs verified.")
    print("Wrote Task 4 graph construction review reports. Stale-run policy remains unset.")


if __name__ == "__main__":
    main()
