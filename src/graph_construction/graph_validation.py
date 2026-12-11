"""Verify immutable Task 2 and Task 3 inputs before using graph data."""

from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from src.data_preparation.feature_validation import read_json, require, verify_inputs
from src.data_preparation.source_loader import sha256_file


def feature_path(folder, manifest, table):
    name = manifest["tables"][table]["path"]
    path = (folder / name).resolve(strict=True)
    require(Path(name).name == name and path.parent == folder.resolve(), f"Unexpected feature artifact path {name}")
    return path


def verify_graph_inputs(root, config):
    folder = root / "data/preprocessed" / config["dataset_version"]
    path = folder / "feature_manifest.json"
    digest = sha256_file(path)
    require(digest == config["task3_manifest_sha256"], "Task 3 manifest SHA-256 mismatch")
    manifest = read_json(path)
    report = read_json(root / "reports/data_audit/feature_engineering_report.json")
    require(manifest == report["feature_manifest"] and manifest["deterministic_rerun"], "Unexpected Task 3 manifest")
    require(manifest["config"]["splits"] == config["splits"] and manifest["dataset_version"] == config["dataset_version"],
            "Task 3 and Task 4 partitions or dataset differ")
    fit = read_json(folder / "normalization_parameters.json")
    split = read_json(folder / "split_manifest.json")
    require(fit == report["normalization"] and split == report["split_manifest"] and fit["fit_partition"] == "train",
            "Task 3 normalization or split manifest differs")
    foundation = verify_inputs(root, manifest["config"])
    require(foundation == report["integrity_after"], "Pinned Task 2 inputs differ from Task 3")
    info = {
        "task2": foundation,
        "task3_manifest_sha256": digest,
        "task3_metadata": {},
        "task3_tables": {},
    }
    for filename in ("feature_manifest.json", "normalization_parameters.json", "split_manifest.json"):
        meta = folder / filename
        fingerprint = {"bytes": meta.stat().st_size, "sha256": sha256_file(meta)}
        require(report["post_publication_validation"]["json_manifest_files"][filename] == fingerprint,
                f"Task 3 metadata SHA-256 mismatch in {filename}")
        info["task3_metadata"][filename] = fingerprint
    for table, metadata in manifest["tables"].items():
        artifact = feature_path(folder, manifest, table)
        with pq.ParquetFile(artifact) as rows:
            count, schema = rows.metadata.num_rows, rows.schema_arrow
        fingerprint = {"rows": count, "bytes": artifact.stat().st_size, "file_sha256": sha256_file(artifact)}
        require(all(fingerprint[key] == metadata[key] for key in fingerprint), f"Task 3 artifact SHA-256/count mismatch in {table}")
        require([(field.name, str(field.type), field.nullable) for field in schema] ==
                [(field["name"], field["type"], field["nullable"]) for field in metadata["schema"]],
                f"Task 3 schema mismatch in {table}")
        info["task3_tables"][table] = fingerprint
    for table, rows in (("train_features", 1178918), ("station_features", 3409200), ("train_prediction_targets", 1282325)):
        require(info["task3_tables"][table]["rows"] == rows, f"Unexpected release count in {table}")
    for table, count in (("train_features", 54), ("station_features", 55), ("temporal_features", 7), ("baseline_station_features", 5)):
        require(sum(map(len, manifest["tables"][table]["feature_allowlist"].values())) == count, f"Unexpected {table} allowlist count")
    eligible = pl.scan_parquet(feature_path(folder, manifest, "train_prediction_targets")).filter("target_candidate_eligible")
    counts = dict(eligible.group_by("split").len().collect().iter_rows())
    require(counts == {"train": 579195, "validation": 49962, "test": 145878}, "Unexpected eligible visit cohort")
    stations = pl.scan_parquet(feature_path(folder, manifest, "station_prediction_targets"))
    intervals = pl.scan_parquet(feature_path(folder, manifest, "station_target_intervals"))
    station_count = stations.filter("target_available").join(intervals, on=["split", "target_hour"]).select(pl.len()).collect().item()
    require(station_count == 1540923, "Primary station-horizon cohort changed")
    info["eligible_visit_candidates_by_split"] = counts
    info["available_actual_station_horizon_targets"] = station_count
    return folder, manifest, fit, info
