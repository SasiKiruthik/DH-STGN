"""Write the validation reports and a review-gated release record."""

import json

from .release import BOUNDS, check, sha


STATUS = "validated_pending_user_acceptance"
REPORT_DIR = "reports/data_audit"
REPORT_NAMES = ("final_data_layer_validation.md", "final_data_layer_validation.json", "model_input_contract.md",
                "model_input_contract.json", "learning_phase_handoff.md")


def table(head, rows):
    def row(values):
        return "| " + " | ".join(str(value).replace("|", "\\|") for value in values) + " |"

    return [row(head), row(["---"] * len(head)), *(row(values) for values in rows), ""]


def summary_md(result):
    status = result["release_status"]
    lines = [
        "# DH-STGN final Data & Preparation Layer validation", "",
        f"Release status is `{status}`. Git reference `{result['git']['commit']}`.", "",
        "## Validation findings", "",
        *table(("Classification", "Check", "Evidence"),
               ((row["severity"], row["check"], row["evidence"]) for row in result["findings"])),
        f"Wall time was {result['wall_seconds']:.3f} seconds. Peak audit-process memory was "
        f"{result['process_peak_rss_bytes']/2**30:.2f} GiB. These are CPU data-layer measurements.", "",
    ]
    if status != STATUS:
        return "\n".join(lines + ["Release freeze is blocked by the failed mandatory check.", ""])
    d = result["details"]
    lines += [
        "## Source, splits and sample populations", "",
        f"Reconciled {d['source']['original_observations']:,} original visits and "
        f"{d['source']['normalized_original_labels']:,} typed arrival/departure labels. "
        "Raw schedule, station and topology counts match their descendants. All 30 TMA observations remain unmapped. "
        "The literal NAN station code and all 745 leading-zero service IDs are preserved.", "",
        *table(("Partition", "Start minute", "End exclusive minute", "Eligible original visits"), (
            (name, *span, f"{d['cohort']['eligible_by_split'].get(name,0):,}") for name,span in BOUNDS.items())),
        f"The whole-run quarantine flags {d['cohort']['quarantined_runs']:,} candidate runs across accepted boundaries. "
        "Nine cutoff/horizon combinations crossing station partition boundaries were excluded. Supervised train labels have "
        "strictly positive realized leads. The split approximates the base-paper protocol using assumed Asia/Kolkata wall time.", "",
        *table(("Family", "Queries", "Supervised", "Unique supervised visits"), (
            (name,row["rows"],row["supervised"],row["unique_targets"]) for name,row in d["forecasts"].items() if name!="overlap")),
        f"The families share {d['forecasts']['overlap']['shared_visits']:,} visits and cover "
        f"{d['forecasts']['overlap']['union_visits']:,} in union. Repeats increase exposure to certain visits. "
        "Later comparisons can use equal query weights, inverse multiplicity within each visit and family, or a predeclared "
        "single issue per visit or horizon. Weight selection awaits the Learning phase.", "",
        *table(("Family", "Split", "Step", "Queries", "Supervised", "Visits", "Runs", "Missing", "Lead P50/P95 min", "Severe %"), (
            (family,r["split"],r["station_step"],r["queries"],r["supervised"],r["unique_visits"],r["supervised_runs"],
             r["missing_supervision"],f"{r['lead_p50']}/{r['lead_p95']}",
             f"{100*r['severe']/r['supervised']:.2f}" if r["supervised"] else "Unavailable")
            for family,s in d["forecasts"].items() if family!="overlap" for r in s["breakdown"])),
        "Exact exclusion reasons, overdue counts, lead quantiles and repetition histograms are in the JSON report.", "",
        "## Station and hierarchical supervision", "",
        *table(("View", "Targets", "Full", "Partial", "Unmatched", "Unique full station-hours", "Unique full multi-visit station-hours"), (
            (name,r["valid_station_horizon_rows"],r["complete"],r["partial"],r["unmatched"],
             r["underlying_full_alignment_hours"],r["underlying_full_multi_visit_hours"])
            for name,r in d["station_hierarchy"]["views"].items())),
        "Underlying station-hours collapse repeated horizon views. An underlying group supports complete consistency if at least "
        "one eligible cutoff covers the entire cohort. Complete groups matched exact source visit sets and integer delay sums. "
        "Means were compared at an absolute tolerance of 1e-10 minutes. Partial groups retain their own subset means and mask.", "",
        *table(("View", "Split", "Horizon", "Size", "Groups", "Full", "Partial", "None", "Mean coverage %"), (
            (view,r["split"],r["horizon_hours"],r["group_size"],r["groups"],r["complete"],r["partial"],r["unmatched"],
             f"{100*r['mean_coverage']:.2f}") for view,s in d["station_hierarchy"]["views"].items()
            for r in s["coverage_by_split_horizon_and_size"])),
        "Both station views use the same eligible source cohort. Empty cells have a false target mask and null label. "
        "The JSON report has station coverage, missing targets by split/horizon, delay quantiles and group-size distributions.", "",
        "## Causal inputs and graph coverage", "",
        f"Independent replays covered all {d['dynamic_graph']['hourly_cutoffs']} hourly indices, "
        f"all {d['dynamic_graph']['event_cutoffs']:,} event index rows, and {d['dynamic_graph']['causal_state_updates']:,} "
        f"run-state updates. Reconstructed {d['loader']['sample_counts']['hourly_joint']} hourly and "
        f"{d['loader']['sample_counts']['event_driven']} event-driven public snapshots. The sample includes split boundaries, "
        "extreme graph sizes and simultaneous arrival batches. Every sampled cutoff is recorded in JSON.", "",
        f"Recalculated all {d['features']['historical_station_hours']:,} nonempty historical station-hours and all calendar clocks, "
        f"plus {d['features']['train_snapshot_samples']} train and {d['features']['station_feature_samples']} station feature samples. "
        "Independent training sums, means, population variance and category checks matched the frozen parameters.", "",
        f"Perturbed {d['future_perturbation']['future_rows_perturbed']} future events in an isolated fixture and "
        f"{d['loader']['future_memberships_perturbed']} future hierarchy rows at the read boundary. Earlier populations, state, "
        "edges, interaction ranks and query choices matched. Snapshots and history also loaded with supervision reads blocked. "
        "Strict historical forecast eligibility remains zero.", "",
        "## Loader and batching", "",
        *table(("Operation", "Repetitions", "Median ms", "P95 ms"),
               ((name,r["repetitions"],r["median_ms"],r["p95_ms"]) for name,r in d["loader"]["latency"].items())),
        f"The largest sampled graph had {d['loader']['largest_sampled_graph']['train_node']:,} active train nodes, 4,735 stations "
        f"and {d['loader']['largest_sampled_graph']['edges']:,} relation edges. Reference numeric arrays and supporting "
        f"indexes and masks occupy {d['loader']['reference_normalized_array_bytes']:,} bytes. "
        "New loader instances verify hashes. OS disk caches may remain warm. Station data use a four-hour LRU and service "
        "history loads on first use. The three-snapshot NumPy batch verified type-specific offsets and within-sample edges.", "",
        "## Baseline readiness", "",
        *table(("Baseline", "Available inputs and targets", "Outstanding condition"),
               ((key,*v) for key,v in d["baselines"].items())),
        "Baseline training and scoring await a separate task. Match eligible cohorts, units, horizons, and historical context "
        "when the protocols are approved. [Retained experimental protocol](./experimental_protocol.md)", "",
        "[Model input contract](./model_input_contract.md) · [Learning handoff](./learning_phase_handoff.md) · "
        "[Release freeze manifest](../../configs/data_layer_release.json)", "",
    ]
    return "\n".join(lines)


def contract_md(contract):
    lines = [
        "# DH-STGN frozen model input contract", "",
        "The existing NumPy/Polars loader emits ordered float32 node matrices, with separate categorical indices, "
        "original IDs and presence masks. Input widths are release properties. Hidden widths and sequence lengths await Learning-phase selection.", "",
        "## Node fields", "",
        *table(("Node type", "x shape", "dtype", "Categories and known classes"), (
            (kind, info["x_shape"], info["x_dtype"], {k:v["training_classes"] for k,v in info["categories"].items()})
            for kind,info in contract["nodes"].items())),
    ]
    for kind, info in contract["nodes"].items():
        lines += [f"### {kind} numeric column order", "", ", ".join(f"`{name}`" for name in info["x_order"]), ""]
    lines += [
        "Category index 0 means unknown. The JSON contains exact training vocabularies, numeric and missingness columns, "
        "validity masks and frozen normalization parameters.", "",
        "## Relations", "",
        *table(("Relation", "Endpoint types", "Index axes/dtype", "Attribute axes/dtype", "Ordered numeric attributes"), (
            (name,f"{r['type'][0]} → {r['type'][2]}", f"{r['edge_index_shape']} {r['edge_index_dtype']}",
             f"{r['edge_attr_shape']} {r['edge_attr_dtype']}", ", ".join(r["edge_attr_order"]))
            for name,r in contract["relations"].items())),
        "## Loader and supervision", "",
        *table(("GraphLoader method", "Return contract"), contract["loader_interfaces"].items()),
        "Nodes are keyed by global identities with per-snapshot compact local indices. Resolve forecast run and station "
        "indices through those maps, then batch with type-specific offsets on both relation axes and target references. "
        "Temporal run presence uses stable union IDs and actual relative minutes across separate branches.", "",
        "Train targets are next 1/2/3 scheduled stop occurrences with separate hourly and event-driven query sets. "
        "Use the target availability mask, positive realized lead and split eligibility. Severe delay is reported arrival ≥60 minutes. "
        "Reported departure validity and independent provenance are distinct. All delay labels remain in minutes.", "",
        "Station supervision uses half-open future intervals, the actual-hour primary cohort and scheduled-hour sensitivity. "
        "Absent station targets are null. Only full-cohort groups qualify for direct station consistency. Hierarchical membership, "
        "target-time evidence and realized leads are supervision-only fields.", "",
        "[Exact machine-readable contract](./model_input_contract.json) · [Graph manifest](../../data/graphs/rstgcn_v1/graph_manifest.json)", "",
    ]
    return "\n".join(lines)


HANDOFF = """# Learning & Prediction handoff

Review and accept the frozen release before opening the Learning phase. The approved architecture, four prediction heads, original reported labels and application deliverables govern subsequent work.

1. Validate the PyTorch/PyG adapter in an approved environment. Convert typed node matrices, categories, relation-local int64 indices, float32 edge attributes and validity masks. Verify empty nodes and edges, HeteroData relation shapes, typed batching offsets, target gathering, run-presence remapping and CPU tensor compatibility.
2. Set evaluation cohorts, family weighting, stop-step and hourly horizons, and baseline adaptations. Hourly and event-driven cohorts overlap. Repeated forecasts are correlated.
3. Select temporal sequence lengths, neural dimensions and uncertainty representation in the Learning phase. Preserve recent, daily, weekly and irregular event offsets.
4. Define probability-aware aggregation and consistency. Full station memberships qualify for direct consistency. Partial-cohort loss and dependence assumptions require separate decisions.
5. Preserve departure provenance as unavailable. Scheduled dwell supports the conditional formulation additional_dwell = actual_dwell − scheduled_dwell, departure_delay = arrival_delay + additional_dwell, predicted_departure_delay = predicted_arrival_delay + predicted_additional_dwell, and ETD = ETA + scheduled_dwell + predicted_additional_dwell. Duplicated labels cannot identify nonzero physical dwell residuals.

Strict historical forecast eligibility remains zero. Describe future evaluation as retrospective under the approved candidate-time and availability assumptions. Run states and interactions are proxies.

[Final audit](./final_data_layer_validation.md) · [Model input contract](./model_input_contract.md) · [Approved architecture](../../ARCHITECTURE.md)
"""


def dump(value):
    return json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"


def emit(release, result, contract):
    base = release.root / REPORT_DIR
    freeze = release.root / "configs/data_layer_release.json"
    check(not freeze.exists(), f"Existing release freeze at {freeze}")
    bodies = [summary_md(result), dump(result)]
    if result["release_status"] == STATUS:
        bodies.extend([contract_md(contract), dump(contract), HANDOFF])
    for name, body in zip(REPORT_NAMES, bodies):
        (base / name).write_text(body, encoding="utf-8")
    if result["release_status"] != STATUS:
        return
    m2, m3, m4 = (release.manifests[name] for name in ("task2", "task3", "task4"))
    config = m4["configuration"]
    inv = result["integrity"]
    manifest = {
        "release_identifier": "dhstgn-data-rstgcn-v1", "release_status": STATUS,
        "dataset_version": m2["dataset_version"], "graph_version": m4["graph_version"],
        "dataset_source_commit": release.sources["commit"], "git_commit": result["git"]["commit"], "software": result["software"],
        "source_hashes": inv["sources"], "architecture_sha256": inv["architecture_sha256"],
        "upstream_release_manifests": inv["manifests"], "upstream_metadata_sha256": inv["extra_metadata"],
        "production_table_inventory": inv["tables"], "configuration_sha256": inv["configs"],
        "split_boundaries": config["splits"], "station_horizons_hours": config["station_horizons_hours"],
        "train_horizons_station_steps": config["train_horizons_scheduled_visits"], "severe_delay_threshold_minutes": 60,
        "stale_run_policy": config["activation"], "interaction_window_minutes": 30, "interaction_neighbour_limit": 16,
        "feature_schema": {"path": "configs/feature_schema.json", "allowlists": {k:v["feature_allowlist"] for k,v in m3["tables"].items()}},
        "graph_schema": {"path": "data/graphs/rstgcn_v1/graph_schema.json", "sha256": m4["schema_sha256"],
                         "node_types": m4["node_types"], "relations": m4["relations"]},
        "tests": result["tests"], "validation_counts": result["counts"],
        "validation_reports": {name: {"path": f"{REPORT_DIR}/{name}", "sha256": sha(base / name)} for name in REPORT_NAMES},
        "known_limitations": [row["evidence"] for row in result["findings"] if row["severity"] == "KNOWN LIMITATION"],
        "deferred_checks": [row["evidence"] for row in result["findings"] if row["severity"] == "DEFERRED"],
    }
    with freeze.open("x", encoding="utf-8") as stream:
        stream.write(dump(manifest))
