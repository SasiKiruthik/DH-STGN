"""Preserve the dated policy review and write the production acceptance reports."""

import json

from src.data_preparation.feature_validation import require
from src.data_preparation.preprocessing_reporting import table


def render(result, diagnostic):
    m, s = result["graph_manifest"], result["statistics"]
    actual = next(row for row in s["hierarchical"]["views"] if row["view"] == "actual")
    name = "rstgcn_v1"
    lines = [
        "# DH-STGN Task 4 production graph validation", "",
        "The evaluated release uses a sparse static-plus-delta graph on official RSTGCN September 2024. "
        "The user approved expiration when the latest eligible observation exceeds six hours. A fresh eligible observation "
        "can reactivate a stale run. Eligible terminal evidence closes that candidate run. "
        "The approved architecture and all four prediction heads govern the release.", "",
        "## Input integrity and static graph", "",
        "The five raw files, four Task 2 Parquet files, 14 Task 3 Parquet files, both prior release manifests and the diagram "
        "were fingerprinted before and after production. The current repo commit is recorded in the preserved policy diagnostic.", "",
        *table(("Static check", "Result"), diagnostic["static_validation"].items()),
        f"Task 2 manifest SHA-256 is `{m['inputs']['task2']['preprocessing_manifest_sha256']}`. "
        f"Task 3 manifest SHA-256 is `{m['inputs']['task3_manifest_sha256']}`. "
        f"Diagram SHA-256 is `{m['inputs']['task2']['architecture_sha256']}`. [Training expiration review](./graph_expiration_diagnostic.md)", "",
        "## Sparse dynamic graph and cutoff semantics", "",
        "Every hourly replay uses persistent station indices, separate candidate run identities and only eligible observations "
        "strictly before cutoff. Event-driven requests reconstruct the graph from indexed deltas, with one cutoff per minute "
        "batch at candidate arrival minute +1. Terminal updates and affected-run counts remain audit metadata. "
        "The Task 3 station and temporal tables remain separate immutable dependencies.", "",
        "Both station-edge orientations retain original topology row identity. The released five nonpositive distances "
        "retain connectivity and have null usable distance. Observed edges use the latest run-specific arrival and a separate "
        "reverse relation. Scheduled edges use upcoming static occurrences and retain overdue leads. Potential interactions "
        "are undirected pairs using shared upcoming stations within an inclusive 30-minute timetable window. Degree is at most 16 "
        "after symmetrization. Shared-segment timing and physical interference remain unverified.", "",
        *table(("Split", "Hourly cutoffs", "Mean active trains", "Max active trains", "Max edges",
                "Candidate pairs", "Retained pairs", "Dropped pairs", "Isolated train exposures"), (
            (row["split"], row["hourly_cutoffs"], f"{row['mean_active_train_nodes']:.2f}", row["max_active_train_nodes"],
             row["max_directed_edges"], row["interaction_candidates"], row["interaction_pairs_retained"],
             row["interaction_pairs_dropped"], row["isolated_interaction_train_nodes"]) for row in s["hourly_by_split"]
        )),
        *table(("Split", "Released station edges", "Observed", "Scheduled", "Reverse observed", "Reverse scheduled", "Potential interaction"),
               ((r["split"], *(r["edge_count_" + rel] for rel in ("connected_to", "latest_observed_at", "scheduled_to_visit",
                                                                 "observed_train", "scheduled_train", "potential_interaction")))
                for r in s["hourly_by_split"])),
        *table(("Split", "Event cutoffs", "Mean active runs", "Max active runs"),
               ((r["split"], r["event_cutoffs"], f"{r['mean_active_train_nodes']:.2f}", r["max_active_train_nodes"]) for r in s["event_by_split"])),
        "Degree histograms and graph size quantiles are in the JSON report. Event interaction adjacency is reconstructed on demand. "
        "Event-wide active counts are indexed without materializing national event snapshots. [Node, edge and history specification](./graph_specification.md)", "",
        "## Forecast issuance and original targets", "",
        "Hourly and updated-run passenger queries are issued for the next supported one, two or three static visit occurrences. "
        "They are persisted before supervision is joined. Context is history-only. The outcome join checks the exact occurrence, "
        "Task 3 whole-run quarantine, same split and strictly positive realized lead. Target availability and realized lead are "
        "kept in separate supervision files. Reported departure validity and independent provenance remain distinct.", "",
        *table(("Family", "Queries", "Supervised queries", "Unique supervised visits"),
               ((family, f"{v['queries']:,}", f"{v['supervised']:,}", f"{v['unique_visits']:,}") for family, v in s["forecasts"].items())),
        *table(("Family", "Split", "Step", "Queries", "Supervised", "Severe", "Overdue scheduled", "Median realized minutes", "P95 realized minutes"),
               ((f, r["split"], r["station_step"], r["queries"], r["supervised"], r["severe"], r["scheduled_overdue"],
                 r["median_realized_lead_minutes"], r["p95_realized_lead_minutes"])
                for f, stats in s["forecasts"].items() for r in stats["by_split_and_step"])),
        *table(("Family", "Mutually exclusive outcome", "Queries"),
               ((f, r["supervision_outcome"], r["len"]) for f, stats in s["forecasts"].items() for r in stats["exclusive_outcomes"])),
        "Repeated query histograms and disjoint outcomes are recorded separately from the overlapping scheduled-overdue condition. "
        "The underlying visit labels are identical to Task 3. The project retains all four heads and zero independently observed departure labels.", "",
        "## Station hierarchy and probabilistic scope", "",
        f"The actual-hour view reconciles {actual['station_horizon_targets']:,} original supervised station-horizon targets. "
        "The sparse interval join preserves the scheduled-hour sensitivity on the same Task 3 cohort. "
        "Station cells without observations have a null target and a false availability mask. "
        "Alignment counts exact source visit membership at the same cutoff and interval. Partial alignment retains the original "
        "full station target and a distinct matched-subset diagnostic. Direct consistency requires the full-cohort mask.", "",
        *table(("View", "Station targets", "Full", "Partial", "None", "Matched visits", "All visits", "Mean group coverage"),
               ((r["view"], *(r[k] for k in ("station_horizon_targets", "complete", "partial", "unmatched", "matched_memberships", "all_memberships")),
                 f"{100*r['mean_coverage_ratio']:.2f}%") for r in s["hierarchical"]["views"])),
        "Membership and target fields stay outside graph input loading. Probabilistic aggregation and the partial-cohort loss design "
        "remain Learning-phase decisions.", "",
        "## Normalization, temporal loader and leakage tests", "",
        "Frozen Task 3 station, temporal and service-history definitions reuse their original parameters. New run-state fields "
        "are fitted once per distinct state exposed in training. Age and dynamic relations are fitted on training-hour exposures, "
        "with repeated exposures counted explicitly. Static edge parameters use each released record once. Validation and test "
        "values do not enter fits. The schema lists numeric, categorical, binary, and derived missingness columns.",
        "",
        "Recent, daily, weekly and event histories carry separate cutoffs, true time offsets and run-presence masks. "
        "The loader validated empty relations, index bounds, finite encoded values, query masking, and independent supervision access. "
        "PyTorch and PyTorch Geometric were absent in the local environment. The graph loader uses NumPy and existing Arrow/Polars tools.", "",
        *table(("Public loader check", "Seconds"), result["loader_validation"].items()),
        *table(("Materialization", "Elapsed seconds", "Process peak RSS (MiB)"),
               ((i, row["wall_seconds"], f"{row['process_peak_rss_bytes']/2**20:.2f}") for i, row in enumerate(result["runs"], 1))),
        f"Total measured production time was {result['total_wall_seconds']:.3f} s. "
        f"Peak process RSS was {result['peak_process_rss_bytes']/2**20:.2f} MiB. "
        "The two full staged runs matched logical Parquet fingerprints, order, data types, supervision masks, split and normalization. "
        "Per-stage runtimes and table schemas are recorded in JSON.", "",
    ]
    for stage, test in result["tests"].items():
        lines += [f"{stage.capitalize()} materialization test gate", "", "```text", test["output"], "```", ""]
    lines += [
        "## Output inventory", "",
        *table(("Path", "Rows", "Bytes", "Logical SHA-256"),
               ((path, row["rows"], row["bytes"], row["logical_sha256"]) for path, row in m["artifacts"].items())),
        "Graph manifest, schema and fitted parameters are published alongside the tables. "
        f"[Graph manifest](../../data/graphs/{name}/graph_manifest.json) · [Graph schema](../../data/graphs/{name}/graph_schema.json) "
        f"· [Graph normalization](../../data/graphs/{name}/graph_normalization_parameters.json)", "",
        "## Scientific limitations and next review", "",
        "Source date keys and candidate event availability are retrospective assumptions. Verified issue times, operating rosters and "
        "independent departure events remain unavailable. Strict historical forecasting eligibility is zero. Six-hour expiry is an "
        "engineering staleness policy. Potential interactions carry no verified physical conflict or causal interpretation. "
        "Model self-loops, sampling weights, temporal neural sequence lengths and all architecture implementation remain deferred. "
        "Task 4 is ready for review before Task 5.", "",
    ]
    return "\n".join(lines)


def reports(root, result):
    folder = root / "reports/data_audit"
    former = folder / "graph_construction_report.json"
    former_md = folder / "graph_construction_report.md"
    if not (folder / "graph_expiration_diagnostic.json").exists():
        for suffix, source in (("json", former), ("md", former_md)):
            with (folder / f"graph_expiration_diagnostic.{suffix}").open("xb") as stream:
                stream.write(source.read_bytes())
    diagnostic = json.loads((folder / "graph_expiration_diagnostic.json").read_text(encoding="utf-8"))
    require(diagnostic["status"] == "awaiting_expiration_policy_approval", "Missing original policy evidence")
    machine = result | {"expiration_policy_diagnostic": diagnostic}
    markdown = render(result, diagnostic)
    former.write_text(json.dumps(machine, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    former_md.write_text(markdown, encoding="utf-8")
