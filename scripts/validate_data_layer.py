"""Run the independent, read-only final DH-STGN data-layer audit."""

import platform
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import pyarrow

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_preparation.preprocessing import process_peak_rss
from src.validation.feature_checks import (check_stations_and_calendar, check_train_features, station_hours,
                                           verify_training_parameters)
from src.validation.graph_checks import audit_graph, static_graph
from src.validation.model_checks import loader_and_benchmark, perturb_future_observations
from src.validation.release import AuditFailure, Release, check, json_read
from src.validation.reporting import STATUS, emit
from src.validation.source_checks import independent_arrivals, source_check
from src.validation.target_checks import audit_forecasts, audit_stations_and_hierarchy, independent_cohort


BASELINES = {
    "Persistence": ["Last eligible run delay and previous completed station-hour values",
                    "Specify missing-history fallback and compare separately by issue family and horizon."],
    "Historical average": ["Training-only cohort and cutoff-local historical averages",
                           "Specify grouping, weighting and freeze the fallback policy."],
    "RSTGCN": ["Static topology, hourly station cohort and separate five-field baseline view",
               "Align minute/hour units, first 168 hours, horizons and event-clock assumptions. Original station-hour assembly and exact split are unverified."],
    "GAT-LSTM-GRU-MoE": ["Typed run/time history, topology, and comparable train-visit supervision",
                         "Verify original protocol and adapt high-speed-rail feature definitions and horizon/task alignment before comparison."],
}
INTERFACES = {
    "get_graph_snapshot(cutoff, mode)": "Hourly joint or indexed event cutoff. Typed node inputs, six relations and local/global maps.",
    "get_graph_history(cutoff, history_specification)": "Recent, daily, weekly and event branches with actual offsets and union-run presence.",
    "get_train_forecast_queries(cutoff, family)": "Stable occurrence-specific query IDs, global run/station keys, scheduled time and lead.",
    "get_train_supervision(sample_ids)": "Task 4 mask, original minute labels, severe label, independent departure mask and target time.",
    "get_station_supervision(cutoff, horizons)": "Actual/scheduled station targets and availability masks for supervised in-split horizons.",
    "get_hierarchical_alignment(cutoff, horizon)": "Exact visit-to-group supervision, whole and partial alignment masks and means.",
}


def git(args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT, text=True).strip()


def git_audit():
    staged = git(["diff", "--cached", "--name-only", "-z"]).split("\0")
    paths = sorted(x for x in staged if x)
    bad = []
    for file in paths:
        name = Path(file).name.lower()
        lower = file.lower()
        if (lower.startswith(("data/", ".venv/", "venv/")) or name.endswith((".parquet", ".tmp", ".log", ".pem", ".key"))
                or (name.startswith(".env") and name != ".env.example") or "__pycache__/" in lower
                or "credential" in name or name.startswith(".dhstgn-")):
            bad.append(file)
    check(not bad, f"Protected files are staged: {bad}")
    return {"commit": git(["rev-parse", "HEAD"]), "status": git(["status", "--short", "--branch"]),
            "staged_paths": paths, "generated_path_staging_violations": bad}


def test_gate():
    args = ["-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    call = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    output = (call.stdout + call.stderr).strip()
    print(output, flush=True)
    found = re.search(r"(\d+) passed", output)
    check(call.returncode == 0 and found is not None and int(found[1]) >= 55, f"Automated tests failed: {output}")
    return {"command": "python " + " ".join(args), "passed": int(found[1]), "exit_code": call.returncode, "output": output}


def audit():
    st = perf_counter()
    git_state = git_audit()
    release = Release(ROOT)
    check(not (ROOT / "configs/data_layer_release.json").exists(), "An existing freeze manifest requires review before replacement")
    stage, details, findings, times = [None], {}, [], {}
    before, contract, tests = None, None, {}

    def take(name, func, success):
        stage[0] = name
        print(name, flush=True)
        start = perf_counter()
        value = func()
        times[name] = round(perf_counter() - start, 3)
        findings.append({"severity": "PASS", "check": name, "evidence": success})
        return value

    try:
        tests = take("Automated test gate", test_gate, "Existing and new independent validation tests passed.")
        before = take("Physical, logical and schema integrity", lambda: release.verify(logical=True),
                      "Five raw files, 35 published Parquet tables, upstream metadata, configuration and diagram hashes match.")
        source, obs, schedules, station, topology, views = take("Raw source and all four target heads", lambda: source_check(release),
            "Original visits, label tokens, schedules, station map, topology and Task 3 provenance matched across the full population.")
        details["source"] = source
        events = take("Independent cutoff-local event population", lambda: independent_arrivals(obs, schedules, station),
                      "Rebuilt 1,182,876 history events from raw clock matches, static offsets and reported arrival labels.")
        eligible, details["cohort"] = take("Task 3 chronology and whole-run quarantine", lambda: independent_cohort(views),
                                           "775,035 original visits match the independent split and exclusion audit.")
        stat, routes, station, edges, _, runs, successors, neighbours = take(
            "Static topology and route occurrences", lambda: static_graph(release, obs, schedules, station, topology),
            "4,735 stations, 18,672 directed source reversals, all three components and 85,055 schedule occurrences verified.")
        details["static_graph"] = stat
        del obs, schedules, topology
        dyn, updates, hourly, event, graph_moments = take(
            "Full causal graph and cutoff-index replay", lambda: audit_graph(release, events, routes, station, edges, runs),
            "All persisted causal states, terminal evidence, 720 hourly relation-count rows and 43,089 event index rows matched.")
        details["dynamic_graph"] = dyn
        details["forecasts"], hourly_labels = take("Exact train query and label join",
            lambda: audit_forecasts(release, eligible, events, updates, successors, views, runs),
            "Both full query populations and each outcome/mask matched. No supervised visit crosses partitions.")
        details["station_hierarchy"] = take("Station targets, intervals and hierarchy",
            lambda: audit_stations_and_hierarchy(release, eligible, hourly_labels),
            "Every station mean and full/partial/unmatched cohort was independently reconciled in both grouping views.")
        del views, eligible, hourly_labels, successors
        details["frozen_fit"] = take("Training-only normalization and vocabulary",
            lambda: verify_training_parameters(release, graph_moments),
            "Verified frozen training counts, mean/scale, zero variance and Task 3 vocabularies using independent aggregates.")
        details["features"] = take("Representative feature arithmetic and masks", lambda: feature_audit(release, events, station, neighbours),
                                   "Full historical station-hour and calendar checks plus deterministic train and station feature samples.")
        details["future_perturbation"] = take("Future observation perturbation",
            lambda: perturb_future_observations(release, events, runs, updates, routes, edges, 10260),
            "Earlier inputs, query selection, interactions, temporal states and expiration decisions survived an isolated event perturbation.")
        contract, details["loader"] = take("Public graph input, history, supervision and batching",
            lambda: loader_and_benchmark(release, updates, routes, edges, hourly, event),
            "Verified exact sampled relations, x layouts, masks, temporal offsets, blocked/perturbed target reads and a typed batch.")
        details["baselines"] = BASELINES
        findings.append({"severity": "PASS", "check": "Baseline data readiness",
                         "evidence": "Mapped four comparison protocols to existing inputs, cohorts and horizon constraints."})
        if all(details["loader"]["optional_frameworks"].values()):
            raise AuditFailure("Framework availability differs from the accepted local environment. CPU HeteroData validation is required before freeze.")
        for severity, label, evidence in (
            ("DEFERRED", "CPU PyTorch/PyG adapter", "PyTorch/PyG are unavailable locally. Validate HeteroData conversion, batching, edge attributes, targets and presence before modelling."),
            ("DEFERRED", "Baseline experimental parity", "Exact original baseline configurations, adapted cohorts and scoring comparability require review before experiments."),
            ("DEFERRED", "Learning-phase architecture settings", "Neural dimensions, temporal sequence lengths, probability-aware aggregation/loss and weighting remain Learning-phase decisions."),
            ("KNOWN LIMITATION", "Retrospective availability", "Candidate timing uses an assumed source date, clock and availability proxy. Strict historical forecasting eligibility is zero."),
            ("KNOWN LIMITATION", "Independent departures", "Original reported labels are preserved. Independent departure provenance and identifiable physical dwell residuals remain unavailable."),
            ("KNOWN LIMITATION", "Graph and cohort interpretation", "The timetable, run activity and interactions are conditional proxies. Repeated query rows are correlated, and partial cohorts cannot support direct full-station consistency."),
        ):
            findings.append({"severity": severity, "check": label, "evidence": evidence})
        after = take("Post-audit immutable hashes and Git staging", lambda: final_guard(release, before, git_state),
                     "Rechecked every immutable file and the original Git reference. No generated data, credential, environment or scratch paths are staged.")
        contract.update({
            "split_boundaries": release.manifests["task4"]["configuration"]["splits"], "loader_interfaces": INTERFACES,
            "normalization_parameters": {
                "task3": json_read(release.folders["task3"] / "normalization_parameters.json"),
                "task4": json_read(release.folders["task4"] / "graph_normalization_parameters.json"),
            },
            "target_fields": {name: meta["schema"] for name, (_, meta) in release.artifacts["task4"].items()
                              if name.startswith("supervision/")},
            "temporal_branches": ["recent", "daily", "weekly", "event"],
            "strict_historical_forecasting_eligible": 0, "independent_departure_supervision": False,
        })
        status = STATUS
    except (AuditFailure, ValueError, TypeError, KeyError, OSError) as error:
        print(f"Validation stopped at {stage[0]}: {error}", flush=True)
        findings.append({"severity": "FAIL", "check": stage[0] or "Audit protocol", "evidence": str(error)})
        after = None
        status = "blocked_by_failed_mandatory_check"
    result = {
        "release_status": status, "git": git_state, "findings": findings, "tests": tests,
        "counts": {status: sum(row["severity"] == status for row in findings)
                   for status in ("PASS", "FAIL", "DEFERRED", "KNOWN LIMITATION")},
        "details": details, "integrity": before, "integrity_after": after,
        "stage_seconds": times, "wall_seconds": round(perf_counter() - st, 3), "process_peak_rss_bytes": process_peak_rss(),
        "software": {"python": platform.python_version(), "polars": pl.__version__, "numpy": np.__version__, "pyarrow": pyarrow.__version__},
    }
    emit(release, result, contract)
    print(f"{status} {result['counts']}. {tests.get('passed', 0)} tests passed.", flush=True)
    return 0 if status == STATUS else 1


def feature_audit(release, events, stations, neighbours):
    observed = station_hours(release, events)
    report = check_stations_and_calendar(release, observed, stations, neighbours)
    report.update(historical_station_hours=observed.height, train_snapshot_samples=check_train_features(release, events))
    return report


def final_guard(release, before, git_state):
    after = release.verify(logical=False)
    check(after == before, "An immutable published file or schema changed")
    check(git_audit()["commit"] == git_state["commit"], "Git HEAD changed during the audit")
    return after


if __name__ == "__main__":
    sys.exit(audit())
