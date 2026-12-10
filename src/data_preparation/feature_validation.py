"""Pinned-input checks, schema-aware Parquet validation and target reconciliation."""

import hashlib
import json
from collections import Counter
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .chronological_splitting import PARTITIONS
from .feature_normalization import FeatureFit, numeric_columns
from .schema_validation import SCHEMAS, describe_schema
from .source_loader import inspect_sources, sha256_file


PINNED_ROWS = {"train_observations": 1282325, "train_schedules": 85055, "station_metadata": 4735, "railway_topology": 9336}
LOGICAL_BATCH_ROWS = 32768


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_inputs(root, config):
    folder = root / "data/interim/rstgcn_v1"
    path = folder / "preprocessing_manifest.json"
    manifest_hash = sha256_file(path)
    require(manifest_hash == config["task2_manifest_sha256"], "Task 2 manifest SHA-256 mismatch")
    manifest = read_json(path)
    report = read_json(root / "reports/data_audit/preprocessing_report.json")
    require(manifest == report["production"], "Task 2 report differs from the published manifest")
    source_file = root / "configs/source_manifest.json"
    require(sha256_file(source_file) == manifest["source_manifest_sha256"], "Source manifest differs from Task 2")
    pinned = read_json(source_file)
    _, raw = inspect_sources(root / "data/raw", pinned)
    require(raw == manifest["runs"][0]["raw_before"] == manifest["runs"][-1]["raw_after"], "Raw inventory mismatch")
    arch = sha256_file(root / "docs/DH-STGN_Architecture.webp")
    require(arch == pinned["architecture_sha256"] == manifest["runs"][0]["architecture_sha256_before"],
            "Approved architecture fingerprint mismatch")
    files = {}
    for table, rows in PINNED_ROWS.items():
        filename = f"{table}.parquet"
        p = folder / filename
        info = {"file_sha256": sha256_file(p), "bytes": p.stat().st_size}
        require(info == manifest["files"][filename], f"Task 2 content mismatch in {filename}")
        with pq.ParquetFile(p) as reader:
            require(reader.metadata.num_rows == rows and reader.schema_arrow.equals(SCHEMAS[table], check_metadata=True)
                    and describe_schema(reader.schema_arrow) == manifest["logical_tables"][table]["schema"],
                    f"Task 2 schema/count mismatch in {filename}")
        files[filename] = info | {"rows": rows}
    return {"raw": raw, "interim": files, "preprocessing_manifest_sha256": manifest_hash, "architecture_sha256": arch}


def unit(name):
    if ("timestamp" in name or "cutoff" in name or "interval_" in name or "_available_at" in name
            or name.startswith("candidate_") and name.endswith(("arrival", "departure"))):
        return "assumed wall time unless verified field"
    if name.endswith("_minutes"):
        return "minutes"
    if name.endswith("_km") or name == "distance_raw":
        return "kilometres"
    if name.endswith("_hours"):
        return "hours"
    if name.endswith(("_ratio", "_sin", "_cos")):
        return "dimensionless"
    if name.endswith("_count") or name in ("ntrains", "ntrains_raw", "station_degree", "template_departure_slots"):
        return "count"
    return "identifier, index or flag"


def field_roles(schema, spec):
    allows = {name: kind for kind, names in spec["allowlist"].items() for name in names}
    require(set(allows) <= set(schema.names), "An explicit feature allowlist entry is missing")
    require(len(allows) == sum(len(names) for names in spec["allowlist"].values()), "Duplicate allowlist entry")
    require(not allows or spec["kind"] in ("primary_input", "baseline_input"), "Invalid model-input role")
    result = []
    for field in schema:
        if field.name in allows:
            role = allows[field.name] + "_feature"
        elif field.name in spec["keys"]:
            role = "key"
        elif pa.types.is_boolean(field.type):
            role = "quality_mask"
        elif spec["kind"] in ("supervision", "target_index"):
            role = "target_only"
        elif spec["kind"] == "historical_source":
            role = "completed_history"
        else:
            role = "audit_or_join_metadata"
        result.append({"name": field.name, "type": str(field.type), "nullable": field.nullable,
                       "role": role, "unit": unit(field.name), "model_input": field.name in allows})
    return result


def write_table(path, blocks, batch_rows, spec):
    """Coalesce small train blocks while keeping station writers bounded."""
    blocks = (blocks,) if isinstance(blocks, pl.DataFrame) else blocks
    writer, pending, count = None, [], 0
    try:
        for block in blocks:
            pending.append(block)
            count += block.height
            if count < batch_rows:
                continue
            combined = pl.concat(pending).to_arrow()
            if writer is None:
                field_roles(combined.schema, spec)
                writer = pq.ParquetWriter(path, combined.schema, compression="zstd")
            writer.write_table(combined, row_group_size=batch_rows)
            pending, count = [], 0
        if pending:
            combined = pl.concat(pending).to_arrow()
            if writer is None:
                field_roles(combined.schema, spec)
                writer = pq.ParquetWriter(path, combined.schema, compression="zstd")
            writer.write_table(combined, row_group_size=batch_rows)
        require(writer is not None, f"No schema or rows produced for {path.name}")
    finally:
        if writer is not None:
            writer.close()


def analyze_table(path, spec):
    keys = spec["keys"]
    key_stats = (pl.scan_parquet(path).select(pl.len().alias("rows"), pl.struct(keys).n_unique().alias("unique"),
                                            pl.any_horizontal(pl.col(keys).is_null()).sum().alias("null_keys"))
                 .collect().row(0, named=True))
    require(key_stats["rows"] == key_stats["unique"] and key_stats["null_keys"] == 0, f"Invalid primary key in {path.name}")
    with pq.ParquetFile(path) as reader:
        schema = reader.schema_arrow
        fields = field_roles(schema, spec)
        digest = hashlib.sha256(schema.serialize())
        masks = [field["name"] for field in fields if field["role"] in ("quality_mask", "binary_feature")]
        names = schema.names
        nulls = dict.fromkeys(names, 0)
        boolean = dict.fromkeys(masks, 0)
        allow = spec["allowlist"]
        fit = FeatureFit(allow) if allow else None
        coverage = {split: Counter() for split in PARTITIONS} if "split" in names else {}
        rows = 0
        for batch in reader.iter_batches(batch_size=LOGICAL_BATCH_ROWS):
            digest.update(batch.serialize())
            rows += batch.num_rows
            for name, array in zip(names, batch.columns, strict=True):
                nulls[name] += array.null_count
            for name in masks:
                boolean[name] += pc.sum(batch.column(name)).as_py() or 0
            if coverage:
                partition = np.asarray(batch.column("split").to_numpy(zero_copy_only=False))
                for split, counts in coverage.items():
                    subset = partition == split
                    counts["rows"] += int(np.sum(subset))
                    if fit is not None and subset.any():
                        for group in allow.values():
                            for name in group:
                                present = batch.column(name).is_valid().to_numpy(zero_copy_only=False)
                                counts[name] += int(np.count_nonzero(subset & present))
                if fit is not None:
                    fit.update(batch, partition == "train")
        require(rows == reader.metadata.num_rows, f"Footer row count differs in {path.name}")
    parameters = fit.parameters() if fit is not None else None
    if parameters is not None:
        require(parameters["training_rows"] > 0, f"No training-eligible rows in {path.name}")
        columns = [name for group in allow.values() for name in group]
        with pq.ParquetFile(path) as reader:
            for batch in reader.iter_batches(batch_size=LOGICAL_BATCH_ROWS, columns=columns):
                for _ in numeric_columns(batch, allow, parameters):
                    pass
    result = {
        "path": path.name, "rows": rows, "bytes": path.stat().st_size, "file_sha256": sha256_file(path),
        "logical_sha256": digest.hexdigest(), "schema": fields, "keys": spec["keys"],
        "kind": spec["kind"], "lineage": spec["lineage"], "granularity": spec["granularity"],
        "feature_allowlist": allow, "missingness": {name: {"null": count, "percent": 100 * count / rows if rows else 0}
                                                  for name, count in nulls.items()},
        "quality_masks": {name: {"true": val, "false": rows - nulls[name] - val, "null": nulls[name]} for name, val in boolean.items()},
        "coverage_by_split": {split: dict(counts) for split, counts in coverage.items()},
        "target_only_columns": [field["name"] for field in fields if field["role"] == "target_only"],
        "audit_only_columns": [field["name"] for field in fields if field["role"] == "audit_or_join_metadata"],
        "normalization": "training-only separate parameters" if fit is not None else "canonical values",
        "missing_value_policy": ("Canonical nulls retained, numeric view encodes missingness; absent categories map to 0"
                                 if fit is not None else "Canonical nulls retained; sparse missing rows follow table join contract"),
        "split_applicability": "declared split column" if coverage else "all splits or joined to declared interval index",
    }
    return result, parameters


def verify_targets(visits, originals, membership, primary, sensitivity, intervals, grid, station_count):
    match_fields = [
        "source_row_number", "source_row_id", "date_key_raw", "train_number", "station_code", "station_zone",
        "arrival_delay_raw", "departure_delay_raw", "arrival_delay_minutes", "departure_delay_minutes",
    ]
    require(visits.select(match_fields).equals(originals.select(match_fields)), "Original visit identity or labels changed")
    require(visits["strict_historical_forecasting_eligible"].sum() == 0 and visits["independent_departure_provenance"].sum() == 0,
            "Unexpected verified supervision or strict eligibility")
    require(visits["prediction_cutoff"].null_count() == visits.height and visits["forecast_lead_minutes"].null_count() == visits.height,
            "A train forecast sampling policy was applied")
    require(visits.filter(pl.col("station_code") == "TMA").height == 30
            and visits.filter(pl.col("station_code") == "NAN").height == 246
            and visits.filter(pl.col("train_number").str.starts_with("0"))["train_number"].n_unique() == 745,
            "RSTGCN source identifiers were lost")
    require(visits.filter((pl.col("station_code") == "TMA") & pl.col("station_zone").is_not_null()).is_empty(),
            "TMA received an unsupported zone")
    eligible = visits.filter("target_candidate_eligible")
    require(eligible.group_by("candidate_run_id").agg(pl.col("split").n_unique().alias("n")).filter(pl.col("n") != 1).is_empty(),
            "Candidate run supervised in multiple splits")
    require(eligible["source_row_number"].n_unique() == eligible.height, "Target visit is duplicated")
    require(eligible.filter(pl.col("run_crosses_split") | ~pl.col("common_partition")).is_empty(),
            "A boundary-spanning run survived target screening")
    for split, bounds in grid.bounds().items():
        if split == "context":
            continue
        import datetime

        start, end = (datetime.datetime.fromisoformat(bounds[name]) for name in ("start_inclusive", "end_exclusive"))
        sub = intervals.filter(pl.col("split") == split)
        require(sub.filter((pl.col("prediction_cutoff") < start) | (pl.col("target_interval_start") < pl.col("prediction_cutoff"))
                           | (pl.col("target_interval_end") > end)).is_empty(), f"Invalid target interval in {split}")
    details = {}
    for view, target, hour in (("actual", primary, "candidate_actual_hour"), ("scheduled", sensitivity, "candidate_scheduled_hour")):
        subset = membership.filter(pl.col("view") == view).drop("view")
        equality = (eligible.select("station_code", "split", pl.col(hour).alias("target_hour"), "source_row_number")
                    .sort("station_code", "target_hour", "source_row_number"))
        require(subset.equals(equality), f"{view} membership differs from the exact eligible cohort")
        verification = (subset.join(eligible.select("source_row_number", "arrival_delay_minutes"), on="source_row_number",
                                    validate="m:1")
                        .group_by("station_code", "split", "target_hour")
                        .agg(pl.len().cast(pl.Int32).alias("eligible_observation_count"),
                             pl.col("arrival_delay_minutes").sum().cast(pl.Int64).alias("target_delay_sum_minutes"))
                        .sort("station_code", "target_hour"))
        require(verification.select(target.select(verification.columns).columns).equals(target.select(verification.columns)),
                f"{view} hierarchy counts or sums differ")
        require(target.filter(~pl.col("target_available") | (pl.col("eligible_observation_count") <= 0)
                              | (pl.col("target_mean_minutes") != pl.col("target_delay_sum_minutes") / pl.col("eligible_observation_count")))
                .is_empty(), f"{view} station target means differ from contributing labels")
        supported = (target.join(intervals.select("split", "target_hour", "horizon_hours"),
                                 on=["split", "target_hour"], how="inner")
                     .group_by("split", "horizon_hours")
                     .agg(pl.len().alias("available_station_targets"),
                          pl.col("eligible_observation_count").sum().alias("visit_memberships")))
        details[view] = (intervals.group_by("split", "horizon_hours").agg(pl.len().alias("cutoffs"))
                         .join(supported, on=["split", "horizon_hours"], how="left").fill_null(0)
                         .with_columns((pl.col("cutoffs") * station_count).alias("nominal_station_targets"))
                         .with_columns((pl.col("nominal_station_targets") - pl.col("available_station_targets"))
                                       .alias("masked_empty_station_targets"))
                         .sort("split", "horizon_hours").to_dicts())
    return details
