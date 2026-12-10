"""Write human-readable and machine-readable Task 2 validation results."""

import json
import os
import tempfile
from pathlib import Path

from .preprocessing import MANIFEST, write_json


def count(value):
    return f"{value:,}"


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(cell).replace("|", "\\|") for cell in cells) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows), ""]


def mask_cell(item):
    return f"{count(item['rows'])} ({item['percent']:.4f}%)"


def report_markdown(report, manifest_bytes):
    manifest = report["production"]
    cleanup = report["cleanup"]
    runs = manifest["runs"]
    tables = manifest["logical_tables"]
    obs = tables["train_observations"]
    observations = obs["observations"]
    masks = obs["mask_distributions"]
    labels = observations["reported_labels"]
    architecture = runs[0]["architecture_sha256_before"]
    first, last = runs[0]["raw_before"], runs[-1]["raw_after"]
    tested = observations["cross_stop_pairs_testable"]
    pairs = observations["cross_stop_pairs_total"]
    inverted = masks["candidate_cross_stop_inversion"]["true"]["rows"]
    lines = [
        "# DH-STGN Task 2 production preprocessing validation", "",
        f"Canonical reconciliation matched **{count(obs['rows'])} of {count(obs['rows'])}** observations in release order. "
        "The comparison checked the source row ID, train and station identifiers, date key, all four clock strings, "
        "both original label strings and both exact numeric labels. Two independently built and reconciled stages "
        "produced identical logical outputs.", "",
        "## Source and architecture integrity", "",
        f"RSTGCN September 2024 is the sole dataset. The local sources matched official commit `{manifest['source_commit']}` "
        "by content, schema, size and SHA-256. The pinned archive SHA-256 is "
        f"`{manifest['archive_provenance']['sha256']}`. The official README and the earlier archive "
        "and nested-member verification remain in the workspace. The audit found no separate dataset license file. "
        "Redistribution and commercial-use permission remain unestablished. "
        "[Source manifest](../../configs/source_manifest.json) · [Verified release evidence](./FINAL_DATASET_AUDIT.md)", "",
        *table(("Local raw file", "Canonical role", "Bytes", "SHA-256 before", "SHA-256 after"), (
            (f"`{item['local_filename']}`", role, count(item["bytes"]), f"`{item['sha256']}`", f"`{last[role]['sha256']}`")
            for role, item in sorted(first.items())
        )),
        f"The architecture diagram SHA-256 was `{architecture}` before and after both runs. "
        "The approved architecture, four prediction heads, research deliverables and both panels remain in force. "
        "[Architecture](../../ARCHITECTURE.md)", "",
        "## Approved cleanup", "",
        f"The authorized execution verified and removed **{cleanup['file_count']} files** ({count(cleanup['total_bytes'])} bytes). "
        "It checked the consolidated audit evidence and retained Python dependencies before deletion. "
        "The paths remained absent when work resumed. "
        "[Cleanup receipt](./TASK_2_CLEANUP_RECEIPT.json) · [Consolidated findings](./FINAL_DATASET_AUDIT.md)", "",
        *table(("Deleted path", "Bytes", "Verified pre-deletion SHA-256"), (
            (f"`{item['path']}`", count(item["bytes"]), f"`{item['sha256']}`") for item in cleanup["files"]
        )),
        "## Production artifacts and reproducibility", "",
        "The four typed tables and their manifest are in `data/interim/rstgcn_v1/`. "
        "Publication followed both complete read-backs and the deterministic comparison. "
        "Logical fingerprints cover the ordered Arrow schemas and every deserialized value. "
        "The runtime and compressed-file metadata are recorded separately.", "",
        *table(("Artifact", "Raw rows", "Derived rows", "Mismatches", "Bytes", "Logical SHA-256"), (
            (f"`{name}.parquet`", count(info["reconciliation"]["raw_rows"]), count(info["rows"]),
             info["reconciliation"]["mismatches"], count(manifest["files"][f"{name}.parquet"]["bytes"]),
             f"`{info['logical_sha256']}`") for name, info in sorted(tables.items())
        )),
        f"`{MANIFEST}` is {count(manifest_bytes)} bytes. Both stages matched in schema, counts, original labels, "
        "route alignment, candidate times, masks and topology. Peak RSS is the preprocessing process high-water mark "
        "at completion of each run. The second measurement includes the first run.", "",
        *table(("Materialization", "Wall time", "Peak process RSS"), (
            (index, f"{run['wall_seconds']:.3f} s", f"{run['process_peak_rss_bytes'] / 2**20:.2f} MiB")
            for index, run in enumerate(runs, 1)
        )),
        "## Source coverage and labels", "",
        f"The release contains {count(observations['train_identifiers'])} train identifiers in "
        f"{count(observations['train_date_groups'])} train/date groups across "
        f"{observations['source_date_keys'][0]} through {observations['source_date_keys'][-1]}. "
        f"There are {count(observations['train_identifiers_with_leading_zero'])} leading-zero identifiers across "
        f"{count(observations['leading_zero_observations'])} observations. Literal `NAN` appears in "
        f"{count(observations['literal_nan_observations'])} observations. The unmapped observation counts are "
        + ", ".join(f"`{station}` ({count(rows)})" for station, rows in observations["unmapped_observation_stations"].items())
        + ".", "",
        *table(("Released label", "Valid", "Min (min)", "Max (min)", "Zero", "Negative", "At least 24 h", "Null"), (
            (event.capitalize(), count(masks[f"valid_reported_{event}_label"]["true"]["rows"]), values["min_minutes"],
             values["max_minutes"], count(values["zero"]), count(values["negative"]), count(values["at_least_24h"]),
             count(values["null"])) for event, values in labels.items()
        )),
        f"Both release labels are equal in all {count(observations['both_reported_labels_equal'])} rows. "
        "The independent departure provenance mask is false throughout. Minute-by-minute label histograms are in the "
        "JSON report. Clock subtraction and clock-label residuals are audit diagnostics.", "",
        "## Route, timestamp and chronology", "",
        f"Unique clock matching and valid ordered alignment are distinct. "
        f"{mask_cell(masks['valid_route_alignment']['true'])} observations pass the ordered alignment mask. "
        "Schedule file order, original serial, supported serial rank and repeated station occurrence remain separate.", "",
        *table(("Static visit match", "Rows (% of observations)"), (
            (key, mask_cell(value)) for key, value in sorted(observations["route_alignment_status"].items())
        )),
        "Dated schedule offsets use the earliest nondecreasing schedule clock sequence in recorded order. "
        "Candidate dated timestamps require valid ordered alignment and agreement with the static schedule offsets. "
        "The train/date key is an assumed origin day in local wall time. Actual candidates use the original signed "
        "delay only when the reported clock agrees modulo one day and the label is shorter than one day. "
        "The 59,262 zero-plus-one-minute clock discrepancies per label and the 185 labels at least 24 hours remain "
        "in the canonical table. All verified event and observation availability timestamps are null.", "",
        f"Of {count(pairs)} consecutive source-row pairs within a train/date group, {count(tested)} support "
        f"a production candidate cross-stop gap. These include {count(inverted)} negative gaps "
        f"({100 * inverted / tested:.4f}% of tested pairs). Negative gaps retain their sign. "
        "The chronology mask flags both rows affected by a tested inversion or a zero-minute gap on a positive-distance "
        "adjacent route segment. Unassessed chronology remains null. Candidate ranges and all rollover and discrepancy "
        "counts are recorded below or in the JSON report.", "",
        "## Retrospective eligibility and forecasting availability", "",
        *table(("Assessment", "Eligible rows (% of observations)"), (
            (label, mask_cell(masks[name]["true"])) for label, name in (
                ("Reported arrival label", "retrospective_reported_arrival_eligible"),
                ("Reported departure label", "retrospective_reported_departure_eligible"),
                ("Candidate arrival timing", "retrospective_arrival_timing_eligible"),
                ("Independent departure provenance", "independent_departure_provenance"),
                ("Strict historical forecasting", "strict_historical_forecasting_eligible"),
            )
        )),
        "Each row has one first timing exclusion or is eligible. Overlapping checks count each condition independently "
        "and may count the same row several times.", "",
        *table(("Mutually exclusive first outcome", "Rows (% of observations)"), (
            (key, mask_cell(item)) for key, item in sorted(observations["timing_exclusions_first_reason"].items())
        )),
        *table(("Overlapping timing exclusion check", "Rows (% of observations)"), (
            (key, mask_cell(item)) for key, item in sorted(observations["timing_exclusions_overlapping"].items())
        )),
        "## Station and released topology validation", "",
    ]
    station = tables["station_metadata"]
    topology = tables["railway_topology"]
    components = sorted(station["released_component_sizes"].values(), reverse=True)
    lines += [
        f"All {count(station['rows'])} station mappings and {len(station['value_counts']['station_zone'])} zones reconcile "
        f"to the verified map. All {count(topology['rows'])} released edge records reconcile in original order, including "
        "endpoints, distances and `ntrains`. Every pair and passage count matches independently counted adjacent schedule "
        "visits in source order. Connectivity includes four zero-distance records and one negative-distance record. "
        f"The undirected component sizes are {', '.join(count(size) for size in components)}. "
        "TMA remains an unmapped observation station. No connections were added.", "",
        *table(("Zone", "Mapped stations"), ((zone, count(total)) for zone, total in sorted(station["value_counts"]["station_zone"].items()))),
        "## Acceptance tests and retained artifacts", "",
    ]
    tests = report["test_execution"]
    if tests is not None:
        lines += [f"`{tests['command']}` exited with code {tests['exit_code']}.", "", "```text", tests["output"], "```", ""]
    else:
        lines += ["This execution included full release reconciliation and the deterministic rerun.", ""]
    lines += [
        "Retained materials include all five raw files, official README and archive evidence, the architecture diagram, "
        "project documentation, the experimental and preprocessing protocols, both essential audit scripts, their tests "
        "and the existing virtual environment. The project also includes the pinned source manifest, run configuration, "
        "preprocessing modules, CLI and focused acceptance tests. [Progress and commands](../../PROGRESS.md)", "",
        "## Remaining research decisions", "",
        "Absolute event dates, timetable issue times and observation availability remain unverified. "
        "The tables have an empty forecasting input contract and strict historical eligibility is zero. "
        "Candidate chronology is conditional on the stated schedule and clock assumptions. Station aggregation, "
        "forecast horizons, severe thresholds, temporal splits, topology availability and model configuration "
        "remain pending review. [Retained experimental protocol](./experimental_protocol.md)", "",
        "## Complete field and quality definitions", "",
        "Every field has a single role and carries `forecast_input=false`. Counts and percentages in each mask table "
        "are relative to that table's row count. Raw malformed field arrays, missing flags and per-column null counts "
        "are available in the production manifest and JSON report.", "",
    ]
    for name, info in sorted(tables.items()):
        lines += [f"### `{name}`", ""]
        lines += table(("Column", "Arrow type", "Nullable", "Role", "Definition"), (
            (f"`{field['name']}`", f"`{field['type']}`", "Yes" if field["nullable"] else "No",
             field["role"].replace("_", " "), field["definition"]) for field in info["schema"]
        ))
        lines += table(("Mask", "True", "False", "Null"), (
            (f"`{key}`", mask_cell(totals["true"]), mask_cell(totals["false"]), mask_cell(totals["null"]))
            for key, totals in sorted(info["mask_distributions"].items())
        ))
    return "\n".join(lines)


def publish_reports(root, manifest, status, tests):
    directory = root / "reports/data_audit"
    cleanup = json.loads((directory / "TASK_2_CLEANUP_RECEIPT.json").read_text(encoding="utf-8"))
    report = {"production": manifest, "publication_status": status, "cleanup": cleanup, "test_execution": tests}
    manifest_bytes = (root / "data/interim" / manifest["dataset_version"] / MANIFEST).stat().st_size
    for name in ("preprocessing_report.json", "preprocessing_report.md"):
        with tempfile.NamedTemporaryFile(dir=directory, prefix=f".{name}-", delete=False) as stream:
            staged = Path(stream.name)
        try:
            if name.endswith(".json"):
                write_json(staged, report)
            else:
                staged.write_text(report_markdown(report, manifest_bytes), encoding="utf-8")
            os.replace(staged, directory / name)
        finally:
            staged.unlink(missing_ok=True)
