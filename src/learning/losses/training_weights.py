"""Training-only repeated-issue weights derived from immutable sidecars."""

from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
from types import MappingProxyType

import numpy as np
import polars as pl
import torch

from src.graph_construction.graph_validation import feature_path
from src.graph_construction.hierarchical_alignment import KEY
from src.validation.release import json_read, sha

from ..data.input_validation import require


FAMILIES = ("hourly_joint", "event_driven")
VIEWS = ("actual", "scheduled")
RELEASE_HOURS = 30 * 24
EXPECTED_CUTOFFS = dict(zip(FAMILIES, (386, 23160), strict=True))


def _packed_keys(keys):
    require(keys.ndim == 2 and keys.shape[1] in (1, 2) and np.issubdtype(keys.dtype, np.integer)
            and (keys >= 0).all(), "Invalid multiplicity key")
    if keys.shape[1] == 1:
        return keys[:, 0]
    require((keys[:, 1] < RELEASE_HOURS).all(), "Target hour exceeds the September release")
    return keys[:, 0] * RELEASE_HOURS + keys[:, 1]


@dataclass(frozen=True)
class Multiplicities:
    keys: np.ndarray
    counts: np.ndarray
    issue_count: int
    denominator: float

    @classmethod
    def from_training_rows(cls, rows, names):
        training = rows.filter(pl.col("split") == "train").select(*names)
        counts = training.group_by(*names).len().sort(*names).collect()
        keys = _packed_keys(counts.select(*names).to_numpy().astype(np.int64))
        counts = counts["len"].to_numpy().astype(np.int64)
        weights = np.reciprocal(counts.astype(np.float64))
        total = math.fsum(counts * weights)
        require((np.isfinite(weights) & (weights >= 0)).all()
                and np.allclose(counts * weights, 1, atol=2e-16, rtol=0)
                and math.isclose(total, len(keys), abs_tol=1e-12),
                "Population weights do not reconcile to one per eligible key")
        keys.setflags(write=False)
        counts.setflags(write=False)
        return cls(keys, counts, int(counts.sum()), float(len(keys)))

    def lookup(self, keys, *, device):
        keys = _packed_keys(keys)
        indices = np.searchsorted(self.keys, keys)
        require((indices < len(self.keys)).all() and np.array_equal(self.keys[indices], keys),
                "Eligible key is absent from the training-only multiplicity inventory")
        return torch.from_numpy(1. / self.counts[indices]).to(device)


@dataclass(frozen=True)
class TrainingWeights:
    strata: dict
    cutoffs: dict
    release_manifest_sha256: str = ""

    def __post_init__(self):
        object.__setattr__(self, "strata", MappingProxyType(dict(self.strata)))
        object.__setattr__(self, "cutoffs", MappingProxyType({name: frozenset(values) for name, values in self.cutoffs.items()}))

    @property
    def fingerprint(self):
        digest = sha256(f"dhstgn-training-multiplicity-v1\n{self.release_manifest_sha256}\n".encode())
        for family, cutoffs in sorted(self.cutoffs.items()):
            digest.update(f"{family}:{len(cutoffs)}\n".encode())
            digest.update(np.asarray(sorted(cutoffs), dtype="<i8").tobytes())
        for key, index in sorted(self.strata.items()):
            digest.update(f"{'/'.join(key)}:{len(index.keys)}\n".encode())
            digest.update(index.keys.astype("<i8", copy=False).tobytes())
            digest.update(index.counts.astype("<i8", copy=False).tobytes())
        return digest.hexdigest()

    def summary(self):
        return {"fingerprint": self.fingerprint, "release_manifest_sha256": self.release_manifest_sha256,
                "cutoffs": {key: len(values) for key, values in self.cutoffs.items()},
                "strata": {"/".join(key): {"issues": entry.issue_count, "denominator": entry.denominator,
                                          "max_multiplicity": int(entry.counts.max(initial=0))}
                           for key, entry in self.strata.items()}}


def _eligible_train_rows(graphs, family, *, hierarchy=False):
    directory = graphs / "supervision"
    queries = pl.scan_parquet(directory / f"{family}_train_queries.parquet").filter(pl.col("split") == "train")
    query_fields = ("cutoff_minute", "target_station_code", "split") if hierarchy else ("split",)
    label_fields = ("candidate_actual_hour", "candidate_scheduled_hour") if hierarchy else ("severe_delay",)
    labels = (pl.scan_parquet(directory / f"{family}_train_supervision.parquet").filter("target_available")
              .select("sample_id", "source_row_number", *label_fields))
    return queries.select("sample_id", *query_fields).join(labels, on="sample_id")


def _check_training_members(graphs, groups):
    """Reconcile exact member rows against eligible hourly query and visit lineage."""
    members = pl.scan_parquet(graphs / "supervision/hierarchical_matches.parquet").filter(pl.col("split") == "train")
    queries = _eligible_train_rows(graphs, "hourly_joint", hierarchy=True).select(
        "sample_id", "source_row_number", "split", "candidate_actual_hour", "candidate_scheduled_hour",
        (pl.col("cutoff_minute") // 60).cast(pl.Int16).alias("cutoff_hour"),
        pl.col("target_station_code").alias("station_code")).with_columns(pl.lit(True).alias("eligible"))
    joined = members.join(queries, on=["sample_id", "source_row_number", "split", "cutoff_hour", "station_code"], how="left")
    valid = (pl.col("eligible").fill_null(False) & (pl.col("target_hour") ==
             pl.when(pl.col("view") == "actual").then(pl.col("candidate_actual_hour"))
               .otherwise(pl.col("candidate_scheduled_hour"))).fill_null(False))
    reduced = joined.group_by(KEY).agg(pl.len().alias("member_count"),
                                       pl.col("source_row_number").n_unique().alias("unique_visits"),
                                       valid.all().alias("valid_members"))
    checked = groups.select(*KEY, "matched_query_count", "matched_unique_visit_count").join(reduced, on=KEY, how="full", coalesce=True)
    require(checked.filter(pl.col("matched_query_count").is_null()
                           | (pl.col("matched_query_count") != pl.col("member_count").fill_null(0))
                           | (pl.col("matched_unique_visit_count") != pl.col("unique_visits").fill_null(0))
                           | (pl.col("matched_query_count") != pl.col("matched_unique_visit_count"))
                           | ~pl.col("valid_members").fill_null(True)).select(pl.len()).collect().item() == 0,
            "Frozen training cohort membership fails exact query, visit or target-interval reconciliation")


def build_training_weights(root: Path, graphs: Path):
    """Read only frozen supervision metadata. No cache or fitting uses held-out rows."""
    manifest = root / "configs/data_layer_release.json"
    release = json_read(manifest)
    require(release["release_identifier"] == "dhstgn-data-rstgcn-v1" and release["release_status"] == "accepted_and_frozen",
            "Task 13 requires the accepted frozen RSTGCN release")
    cutoffs = {}
    for family, index in zip(FAMILIES, ("graph_snapshot_index.parquet", "dynamic/event_cutoff_index.parquet"), strict=True):
        values = (pl.scan_parquet(graphs / index).filter(pl.col("split") == "train")
                  .select("cutoff_minute").collect()["cutoff_minute"])
        require(len(values) == values.n_unique() == EXPECTED_CUTOFFS[family],
                f"Frozen {family} training cutoff count differs")
        cutoffs[family] = values.to_list()
    strata = {}
    for family in FAMILIES:
        rows = _eligible_train_rows(graphs, family)
        # In the accepted adapter both masks equal target_available. Validate the severe labels.
        require(rows.filter(pl.col("source_row_number").is_null() | ~pl.col("severe_delay").is_in([0, 1]).fill_null(False))
                .select(pl.len()).collect().item() == 0, f"Invalid available train supervision in {family}")
        arrival = Multiplicities.from_training_rows(rows, ("source_row_number",))
        strata["arrival", family] = arrival
        strata["severe", family] = arrival
    stations = pl.scan_parquet(graphs / "static/station_nodes.parquet").select("station_code", "station_index")
    path = graphs / "supervision/station_forecast_index.parquet"
    intervals = pl.scan_parquet(path).filter(pl.col("split") == "train").select("split", "target_hour")
    feature_folder = root / "data/preprocessed/rstgcn_v1"
    feature_manifest = json_read(feature_folder / "feature_manifest.json")
    cohorts = pl.scan_parquet(graphs / "supervision/hierarchical_alignment.parquet").filter(pl.col("split") == "train")
    _check_training_members(graphs, cohorts)
    for view, name in zip(VIEWS, ("station_prediction_targets", "station_targets_scheduled_sensitivity"), strict=True):
        rows = (pl.scan_parquet(feature_path(feature_folder, feature_manifest, name))
                .filter((pl.col("split") == "train") & pl.col("target_available"))
                .join(intervals, on=["split", "target_hour"]).join(stations, on="station_code"))
        groups = (cohorts.filter((pl.col("view") == view) & pl.col("target_available") & pl.col("full_cohort_alignment")
                                 & (pl.col("full_station_target_member_count") > 0)
                                 & (pl.col("matched_unique_visit_count") == pl.col("full_station_target_member_count")))
                  .join(stations, on="station_code"))
        strata["station", view] = Multiplicities.from_training_rows(rows, ("station_index", "target_hour"))
        strata["hierarchy", view] = Multiplicities.from_training_rows(groups, ("station_index", "target_hour"))
    return TrainingWeights(strata, cutoffs, sha(manifest))
