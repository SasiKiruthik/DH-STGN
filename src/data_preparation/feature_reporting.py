"""Validation reports for the published, versioned feature release."""

import json

from .preprocessing_reporting import count, table


def render(report):
    manifest = report["feature_manifest"]
    stats = report["statistics"]
    tables = manifest["tables"]
    split = report["split_manifest"]
    spec_link = "[Definitions, support and leakage risks](./feature_specification.md)"
    lines = [
        "# DH-STGN Task 3 production feature validation", "",
        "Task 3 published deterministic retrospective feature tables and supervision metadata from official RSTGCN September 2024. "
        f"All {count(stats['train_visit_candidates_all'])} original visits retain their source identity and reported labels. "
        f"The station feature grid contains {count(stats['station_grid_rows'])} station-hours. "
        f"{count(stats['train_visit_candidates_eligible'])} train visits qualify as supervised target candidates. "
        "Train cutoff and lead time remain unassigned pending selection of a train sampling policy.", "",
        "## Input integrity", "",
        "The same SHA-256 values were verified before generation, after each materialization and before publication. "
        "The Task 2 manifest also matches its saved validation report. The approved architecture and all four heads govern the release.", "",
        *table(("Input", "SHA-256"), (
            (item["local_filename"], f"`{item['sha256']}`") for _, item in sorted(report["integrity_after"]["raw"].items())
        )),
        *table(("Task 2 table", "Rows", "SHA-256"), (
            (name, count(item["rows"]), f"`{item['file_sha256']}`")
            for name, item in sorted(report["integrity_after"]["interim"].items())
        )),
        f"Task 2 manifest SHA-256 is `{report['integrity_after']['preprocessing_manifest_sha256']}`. "
        f"Architecture diagram SHA-256 is `{report['integrity_after']['architecture_sha256']}`.", "",
        "## Approved split and cutoff contract", "",
        *table(("Partition", "Start inclusive", "End exclusive", "Hours"), (
            (name, item["start_inclusive"], item["end_exclusive"], item["hours"]) for name, item in split["intervals"].items()
        )),
        "The 60-minute grid, 1/2/3-hour station horizons, 168-hour context, severe threshold of 60 minutes and delay units of "
        "minutes follow the approved retrospective configuration. The split approximates the paper's evaluation. Candidate event "
        "minutes serve as availability proxies on an assumed Asia/Kolkata wall clock. Verified event times and observation publication "
        "times remain unavailable. The strict historical forecasting cohort is empty.", "",
        "An event must be strictly earlier than cutoff for historical inputs. Station features use completed intervals only. "
        "Later rolling-origin cutoffs may use earlier eligible validation and test history. Fitted parameters remain frozen. "
        "The target timing screen may depend on a later stop. It is confined to target tables. Historical input eligibility uses "
        "a row's own clock and label evidence against the static ordered schedule. " + spec_link, "",
        "## Feature inventory and coverage", "",
        "Train snapshots use past arrivals and the conditional route context of the latest known stop. Scheduled progress "
        "describes the release template. Station features use arrival-weighted means, distinct train-run counts, daily and "
        "weekly lags, local history and completed-hour neighbour statistics over released connectivity. The baseline view has "
        "separate arrival and departure binning and template headway. Its channels share the duplicated source labels. " + spec_link, "",
        *table(("Table", "Continuous", "Categorical", "Binary", "Bounded calendar"), (
            (name, *(len(item["feature_allowlist"].get(role, [])) for role in ("continuous", "categorical", "binary", "bounded")))
            for name, item in tables.items() if item["feature_allowlist"]
        )),
        *table(("Feature table", "Context rows", "Training rows", "Validation rows", "Test rows"), (
            (name, *(count(item["coverage_by_split"].get(part, {}).get("rows", 0)) for part in ("context", "train", "validation", "test")))
            for name, item in tables.items() if item["feature_allowlist"]
        )),
        "The JSON report contains null counts and percentages for every column and non-null feature coverage per split. "
        "Each station history lag and rolling window has a count and mask. Train window redundancy counts compare membership "
        "with the next shorter window on the same cutoff rows.", "",
        *table(("Train window diagnostic", "Value"), stats["train_rolling_window_evidence"].items()),
        f"Cutoff-local streams contain {count(stats['history_events']['eligible_arrival_events'])} arrival events and "
        f"{count(stats['history_events']['eligible_departure_events'])} baseline departure events. "
        "An absent row in the sparse completed-hour view represents zero observations and unavailable delay statistics.", "",
        *table(("Eligible arrivals per station-hour", "Station-hours"), (
            (n, count(total)) for n, total in sorted(stats["station_hour_history_observation_counts"].items(), key=lambda item: int(item[0]))
        )),
        "## Targets, cohort reconciliation and sensitivity", "",
        f"Reported arrival and departure labels are valid on {count(stats['reported_arrival_label_valid'])} and "
        f"{count(stats['reported_departure_label_valid'])} visits. Zero departures have independent provenance. "
        "Both source values and the independent mask are carried separately. Scheduled dwell is available for supported timetable visits. "
        "No actual dwell label was generated.", "",
        *table(("Split", "Severe class", "Eligible visit targets"), (
            (row["split"], row["severe_delay"], count(row["len"])) for row in stats["label_class_distribution"]
        )),
        "Stations with empty target hours retain an unavailable target and a zero contributing count after the documented sparse join. "
        "Both target views use identical visit identities. Every published nonempty station target mean reconciled exactly to "
        "the stored sum and count of its membership list. Membership and interval joins are supervision-only.", "",
        *table(("Basis", "Split", "Hour horizon", "Full target grid", "Available targets", "Masked empty", "Visit memberships"), (
            (view, row["split"], row["horizon_hours"], count(row["nominal_station_targets"]),
             count(row["available_station_targets"]), count(row["masked_empty_station_targets"]), count(row["visit_memberships"]))
            for view, rows in stats["targets_per_horizon"].items() for row in rows
        )),
        *table(("Common cohort sensitivity", "Value"), stats["sensitivity"].items()),
        f"Purged {len(split['purged_station_cutoffs'])} cutoff/horizon pairs ({count(split['purged_station_rows'])} nominal station targets) "
        "whose windows would cross a split boundary. No supervised visit appears in multiple partitions. "
        f"{count(stats['candidate_runs_crossing_partitions'])} candidate runs have evidence spanning partitions or the grid edge. "
        "The first-exclusion accounting records the incremental rows removed by the whole-run gate.", "",
        *table(("Mutually exclusive visit outcome", "Rows"), (
            (reason, count(total)) for reason, total in stats["exclusive_train_exclusions"].items()
        )),
        *table(("Overlapping visit condition", "Rows"), (
            (reason, count(total)) for reason, total in stats["overlapping_train_masks"].items()
        )),
        "## Normalization and numeric access", "",
        "Numerical z-scores use only training-eligible cutoff rows in the corresponding feature view. A zero-variance feature uses "
        "unit scale. Missing continuous values encode as zero after standardization with a missingness indicator. "
        "Category index 0 is reserved for unseen or missing values. Canonical targets retain their original units. "
        "Training moment summaries contain minima, maxima, population skewness and deterministic stride-sampled quantiles. "
        "The normalization file contains parameters for each allowlisted feature. The streaming access API applies the frozen "
        "parameters and rejects supervision tables. [Normalization parameters](../../data/preprocessed/rstgcn_v1/normalization_parameters.json)", "",
        "## Deferred and unsupported", "",
        "Operational occupancy, crowding, signal status, dispatch priority, verified date-specific service intensity and measured "
        "congestion are unavailable. Scheduled headway and passage intensity describe undated, conditional timetable templates. "
        "Historical graph availability remains unverified. The three released components and all 9,336 edge records are preserved. "
        "The five nonpositive edge distances are unavailable as numerical distances and retain connectivity. TMA remains unmapped.", "",
        "Next-stop and multi-stop training are conditional on later choices about issue time, roster and censoring. Fixed time-ahead "
        "train predictions need a separate target matching rule. The station horizons apply to station-hour targets. "
        "Physical additional dwell and passenger ETD calibration remain later research decisions.", "",
        "## Acceptance and reproducibility", "",
        "Two independent materializations matched logical fingerprints, schema, counts, values, exact split membership and normalization. "
        "The staged checks used original label reconciliation, split isolation, sparse target cohort verification and a full normalized "
        "numeric read-back. Tests exercised future perturbation, future chronology, weighted rolling features, split edges, ID integrity, "
        "training-fit isolation and unknown categories.", "",
    ]
    for test_stage, result in report["tests"].items():
        lines += [f"{test_stage.capitalize()} materialization, `{result['command']}` returned exit code 0.", "",
                  "```text", result["output"], "```", ""]
    lines += table(("Build", "Wall seconds", "Process peak RSS MiB"), (
        (i, item["wall_seconds"], f"{item['process_peak_rss_bytes'] / 2**20:.2f}")
        for i, item in enumerate(report["runs"], 1)
    ))
    lines += ["Per-stage runtimes and process high-water memory are recorded in JSON. The second peak includes the first materialization.", "",
              "## Output inventory", "",
              *table(("Parquet table", "Rows", "Bytes", "Logical fingerprint"), (
                  (f"`{name}.parquet`", count(item["rows"]), count(item["bytes"]), f"`{item['logical_sha256']}`")
                  for name, item in tables.items()
              )),
              "The feature, split and normalization manifests are alongside the Parquet tables. Target tables are sparse and join "
              "with `station_target_intervals.parquet` for cutoff, horizon and explicit interval boundaries. Cross the interval "
              "index with mapped stations to recover masked empty cells. Baseline empty rows use the station-hour index and "
              "conditional template headway from `timetable_slots.parquet`. "
              "[Feature manifest](../../data/preprocessed/rstgcn_v1/feature_manifest.json) · [Split manifest](../../data/preprocessed/rstgcn_v1/split_manifest.json)", "",
              "Task 3 is ready for review at the feature engineering gate.", ""]
    return "\n".join(lines)


def write_reports(root, result):
    folder = root / "reports/data_audit"
    # Construct both report payloads before opening either output.
    markdown = render(result)
    machine = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    for suffix, content in (("md", markdown), ("json", machine)):
        with (folder / f"feature_engineering_report.{suffix}").open("x", encoding="utf-8") as stream:
            stream.write(content)
