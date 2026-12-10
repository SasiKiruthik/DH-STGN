"""Fit training-only parameters and stream a finite numeric model-input view."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


class Moments:
    def __init__(self):
        self.n = 0
        self.total = self.square = self.cube = 0.0
        self.minimum, self.maximum = np.inf, -np.inf
        self.samples = []

    def update(self, values, offset):
        vals = values[np.isfinite(values)]
        if not vals.size:
            return
        self.n += vals.size
        self.total += float(np.sum(vals))
        self.square += float(np.sum(vals ** 2))
        self.cube += float(np.sum(vals ** 3))
        self.minimum = min(self.minimum, float(vals.min()))
        self.maximum = max(self.maximum, float(vals.max()))
        sample = values[(-offset) % 97::97]
        self.samples.append(sample[np.isfinite(sample)])

    def parameters(self):
        mean = self.total / self.n if self.n else 0.0
        variance = max(self.square / self.n - mean ** 2, 0.0) if self.n and self.minimum != self.maximum else 0.0
        third = self.cube / self.n - 3 * mean * self.square / self.n + 2 * mean ** 3 if self.n else 0.0
        sample = np.concatenate(self.samples) if self.samples else np.array([])
        return {
            "training_nonnull_count": int(self.n), "mean": mean, "scale": float(np.sqrt(variance)) if variance else 1.0,
            "zero_variance": bool(self.n and not variance), "has_training_support": bool(self.n),
            "min": self.minimum if self.n else None, "max": self.maximum if self.n else None,
            "skewness": third / variance ** 1.5 if variance else None,
            "sample_quantiles_p01_p25_p50_p75_p99": np.quantile(sample, [0.01, .25, .5, .75, .99]).tolist() if sample.size else None,
            "quantile_sample_count": int(sample.size),
        }


class FeatureFit:
    def __init__(self, allowlist):
        self.allowlist = allowlist
        self.moments = {name: Moments() for name in allowlist.get("continuous", ())}
        self.categories = {name: set() for name in allowlist.get("categorical", ())}
        self.training_rows = 0

    def update(self, batch, training):
        count = int(np.sum(training))
        if not count:
            return
        for name, moments in self.moments.items():
            values = batch.column(name).to_numpy(zero_copy_only=False)[training].astype(np.float64)
            moments.update(values, self.training_rows)
        for name, categories in self.categories.items():
            values = batch.column(name).filter(pa.array(training)).unique().to_pylist()
            categories.update(value for value in values if value is not None)
        self.training_rows += count

    def parameters(self):
        return {
            "training_rows": self.training_rows,
            "standardize": {name: stat.parameters() for name, stat in self.moments.items()},
            "categories": {name: {str(value): index for index, value in enumerate(sorted(values), 1)}
                           for name, values in self.categories.items()},
        }


def category_index(value, vocabulary):
    return 0 if value is None else vocabulary.get(str(value), 0)


def numeric_columns(batch, allowlist, params):
    """Use only declared columns. Insert a missing flag for each scaled or bounded value."""
    for role, names in allowlist.items():
        for name in names:
            column = batch.column(name)
            if role == "categorical":
                lookup = params["categories"][name]
                yield name, np.fromiter((category_index(value, lookup) for value in column.to_pylist()),
                                        dtype=np.int32, count=len(column))
                continue
            if role == "binary":
                yield name, column.fill_null(False).to_numpy(zero_copy_only=False)
                if column.null_count:
                    raise ValueError(f"Unexpected null binary feature {name}")
                continue
            values = column.to_numpy(zero_copy_only=False).astype(np.float64)
            missing = np.isnan(values)
            if np.isinf(values).any():
                raise ValueError(f"Infinite canonical feature {name}")
            if role == "continuous":
                stat = params["standardize"][name]
                values = (values - stat["mean"]) / stat["scale"]
            result = np.where(missing, 0.0, values)
            if not np.isfinite(result).all():
                raise ValueError(f"Nonfinite normalized feature {name}")
            yield name, result
            yield name + "__missing", missing


def iter_model_inputs(directory, table, *, baseline=False, batch_size=32768):
    """Yield keys and finite normalized feature arrays without materializing dense copies."""
    manifest = json.loads((directory / "feature_manifest.json").read_text(encoding="utf-8"))
    contract = manifest["tables"][table]
    permitted = "baseline_input" if baseline else "primary_input"
    if contract["kind"] != permitted:
        raise ValueError(f"{table} is outside the {permitted} allowlist")
    parameters = json.loads((directory / "normalization_parameters.json").read_text(encoding="utf-8"))
    allow = contract["feature_allowlist"]
    columns = list(dict.fromkeys([*contract["keys"], *(name for names in allow.values() for name in names)]))
    with pq.ParquetFile(directory / f"{table}.parquet") as source:
        for batch in source.iter_batches(batch_size=batch_size, columns=columns):
            yield batch.select(contract["keys"]), dict(numeric_columns(batch, allow, parameters["tables"][table]))
