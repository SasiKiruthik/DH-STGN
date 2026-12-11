"""Pin and read published artifacts without invoking any producing pipeline."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import yaml


ORIGIN = datetime(2024, 9, 1)
BOUNDS = {"context": (0, 10080), "train": (10080, 33240), "validation": (33240, 36480), "test": (36480, 43200)}
SUPERVISED = ("train", "validation", "test")
END = 43200
HOUR = 60
TOL = 1e-10
GIT_SAFE = ("--no-optional-locks",)
CONFIG_FILES = ("source_manifest.json", "preprocessing.yaml", "feature_engineering.yaml", "feature_schema.json",
                "graph_construction.yaml")
MANIFESTS = {
    "task2": ("data/interim/rstgcn_v1", "preprocessing_manifest.json"),
    "task3": ("data/preprocessed/rstgcn_v1", "feature_manifest.json"),
    "task4": ("data/graphs/rstgcn_v1", "graph_manifest.json"),
}


class AuditFailure(Exception):
    """A failed mandatory requirement with auditable evidence."""


def check(condition, message):
    if not condition:
        raise AuditFailure(message)


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def minutes(name):
    epoch = int((ORIGIN - datetime(1970, 1, 1)).total_seconds() * 1000)
    v = pl.col(name) if isinstance(name, str) else name
    return ((v.cast(pl.Datetime("ms")).cast(pl.Int64) - epoch) // 60000).cast(pl.Int32)


def partition(expr):
    v = pl.col(expr) if isinstance(expr, str) else expr
    value = pl.when((v >= 0) & (v < BOUNDS["context"][1])).then(pl.lit("context"))
    for split in SUPERVISED:
        start, end = BOUNDS[split]
        value = value.when((v >= start) & (v < end)).then(pl.lit(split))
    return value.otherwise(None)


def equal_frame(actual, expected, label):
    """Compare complete row populations with common ordering and logical dtypes."""
    check(actual.shape == expected.shape and actual.columns == expected.columns,
          f"{label}: shape/schema differs ({actual.shape} versus {expected.shape})")
    for name in actual.columns:
        left, right = actual[name], expected[name]
        if left.dtype != right.dtype:
            right = right.cast(left.dtype)
        unequal = ~left.eq_missing(right)
        check(not unequal.any(), f"{label}: {int(unequal.sum())} row differences in {name}; first comparison offset {unequal.arg_true()[0] if unequal.any() else '-'}")


class Release:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.sources = json_read(self.root / "configs/source_manifest.json")
        self.architecture = self.root / "docs/DH-STGN_Architecture.webp"
        self.manifests = {stage: json_read(self.root / folder / name) for stage, (folder, name) in MANIFESTS.items()}
        self.folders = {stage: self.root / folder for stage, (folder, _) in MANIFESTS.items()}
        self.artifacts = {stage: {} for stage in MANIFESTS}
        for name, fields in self.manifests["task2"]["logical_tables"].items():
            file = name + ".parquet"
            self.artifacts["task2"][name] = file, fields | self.manifests["task2"]["files"][file]
        for name, fields in self.manifests["task3"]["tables"].items():
            self.artifacts["task3"][name] = fields["path"], fields
        for name, fields in self.manifests["task4"]["artifacts"].items():
            self.artifacts["task4"][name] = name, fields

    def path(self, stage, name):
        relative, _ = self.artifacts[stage][name]
        path = (self.folders[stage] / relative).resolve(strict=True)
        check(path.is_relative_to(self.folders[stage].resolve()), f"Artifact outside release directory: {relative}")
        return path

    def read(self, stage, name, columns=None):
        return pl.read_parquet(self.path(stage, name), columns=columns)

    def scan(self, stage, name):
        return pl.scan_parquet(self.path(stage, name))

    def raw(self, role):
        return self.root / "data/raw" / self.sources["files"][role]["local_filename_at_verification"]

    def verify(self, *, logical):
        check(sha(self.architecture) == self.sources["architecture_sha256"], "Architecture SHA-256 differs")
        inventory = {"architecture_sha256": sha(self.architecture), "sources": {}, "manifests": {}, "configs": {}, "tables": {}, "extra_metadata": {}}
        for role, meta in self.sources["files"].items():
            path = self.raw(role)
            value = {"path": path.relative_to(self.root).as_posix(), "bytes": path.stat().st_size, "sha256": sha(path)}
            check(value["bytes"] == meta["bytes"] and value["sha256"] == meta["sha256"], f"Raw integrity differs: {role}")
            inventory["sources"][role] = value
        for filename in CONFIG_FILES:
            inventory["configs"][filename] = sha(self.root / "configs" / filename)
        for stage, (folder, name) in MANIFESTS.items():
            p = self.root / folder / name
            check(json_read(p) == self.manifests[stage], f"{stage} manifest changed during inspection")
            inventory["manifests"][stage] = {"path": p.relative_to(self.root).as_posix(), "sha256": sha(p)}
        self._verify_metadata(inventory)
        for stage, files in self.artifacts.items():
            inventory["tables"][stage] = {}
            for name, (_, expected) in files.items():
                path = self.path(stage, name)
                check(path.stat().st_size == expected["bytes"] and sha(path) == expected["file_sha256"],
                      f"{stage} {name}: physical hash or size differs")
                with pq.ParquetFile(path) as reader:
                    schema = reader.schema_arrow
                    fields = [(item.name, str(item.type), item.nullable) for item in schema]
                    check(fields == [(f["name"], f["type"], f["nullable"]) for f in expected["schema"]],
                          f"{stage} {name}: name, dtype or nullability differs")
                    check(reader.metadata.num_rows == expected["rows"], f"{stage} {name}: row count differs")
                    if logical:
                        digest = hashlib.sha256()
                        digest.update(schema.serialize())
                        count = 0
                        for batch in reader.iter_batches(batch_size=16384 if stage == "task2" else 32768):
                            digest.update(batch.serialize())
                            count += batch.num_rows
                        check(digest.hexdigest() == expected["logical_sha256"] and count == expected["rows"],
                              f"{stage} {name}: logical fingerprint differs")
                inventory["tables"][stage][name] = {"path": path.relative_to(self.root).as_posix(),
                                                     "rows": expected["rows"], "bytes": expected["bytes"],
                                                     "sha256": expected["file_sha256"], "logical_sha256": expected["logical_sha256"]}
        return inventory

    def _verify_metadata(self, inventory):
        m2, m3, m4 = (self.manifests[x] for x in ("task2", "task3", "task4"))
        report = self.root / "reports/data_audit"
        t2, t3, t4 = (json_read(report / n) for n in ("preprocessing_report.json", "feature_engineering_report.json",
                                                    "graph_construction_report.json"))
        check(m2 == t2["production"] and m3 == t3["feature_manifest"] and m4 == t4["graph_manifest"],
              "A manifest disagrees with its published validation report")
        check(all(m["deterministic_rerun"] for m in (m2, m3, m4)), "A producing pipeline lacks deterministic release evidence")
        inv = inventory["configs"]
        check(inv["source_manifest.json"] == m2["source_manifest_sha256"]
              and inv["feature_engineering.yaml"] == m3["configuration_sha256"]
              and inv["feature_schema.json"] == m3["schema_contract_sha256"], "Pinned production configuration differs")
        check(inventory["manifests"]["task2"]["sha256"] == m3["config"]["task2_manifest_sha256"]
              and inventory["manifests"]["task3"]["sha256"] == m4["configuration"]["task3_manifest_sha256"],
              "Upstream manifest references do not match")
        for name, meta in t3["post_publication_validation"]["json_manifest_files"].items():
            p = self.folders["task3"] / name
            check(p.stat().st_size == meta["bytes"] and sha(p) == meta["sha256"], f"Task 3 metadata changed: {name}")
            inventory["extra_metadata"][p.relative_to(self.root).as_posix()] = meta["sha256"]
        for name, key in (("graph_schema.json", "schema_sha256"), ("graph_normalization_parameters.json", "normalization_sha256")):
            p = self.folders["task4"] / name
            check(sha(p) == m4[key], f"Task 4 metadata changed: {name}")
            inventory["extra_metadata"][p.relative_to(self.root).as_posix()] = m4[key]
        production = yaml.safe_load((self.root / "configs/graph_construction.yaml").read_text(encoding="utf-8"))
        preprocessing = yaml.safe_load((self.root / "configs/preprocessing.yaml").read_text(encoding="utf-8"))
        check(production == m4["configuration"] and preprocessing == m2["config"], "Current YAML differs from accepted releases")
        check(production["activation"]["stale_expiration"] == 360 and production["potential_interaction_window_minutes"] == 30
              and production["maximum_potential_train_neighbors"] == 16 and production["severe_threshold_minutes"] == 60
              and production["station_horizons_hours"] == production["train_horizons_scheduled_visits"] == [1, 2, 3],
              "Approved graph parameters differ")
        for split, bounds in BOUNDS.items():
            actual = tuple(int((datetime.fromisoformat(v) - ORIGIN).total_seconds() // 60) for v in production["splits"][split])
            check(actual == bounds and production["splits"][split] == m3["config"]["splits"][split], f"Split changed: {split}")
