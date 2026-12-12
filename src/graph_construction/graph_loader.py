"""Read sparse graph inputs and retrieve explicit temporal branches."""

from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa

from src.data_preparation.chronological_splitting import Grid, PARTITIONS
from src.data_preparation.feature_normalization import category_index, numeric_columns
from src.data_preparation.feature_validation import read_json, require
from src.data_preparation.source_loader import sha256_file

from .dynamic_graph import GraphIndex, RUN_CONTINUOUS
from .graph_normalization import encode, encode_edges
from .graph_validation import feature_path


def frozen_encode(frame, allow, fit):
    return dict(numeric_columns(frame.combine_chunks().to_batches(max_chunksize=len(frame) or 1)[0], allow, fit)) if len(frame) else {
        field: np.empty(0, dtype=np.int32 if role == "categorical" else
                        np.bool_ if role == "binary" or field.endswith("__missing") else np.float32)
        for role, fields in allow.items() for name in fields
        for field in ((name, name + "__missing") if role in ("continuous", "bounded") else (name,))
    }


def frozen_columns(encoded, categorical):
    names = [name for name in encoded if name not in categorical]
    return np.column_stack([encoded[name] for name in names]).astype(np.float32), names


def grid_from_manifest(config):
    require(set(config["splits"]) == set(PARTITIONS), "Unexpected graph partition names")
    ordered = {name: config["splits"][name] for name in PARTITIONS}
    return Grid.from_config(config | {"splits": ordered})


class GraphLoader:
    def __init__(self, directory, root=None, *, verify=True):
        self.directory = Path(directory)
        self.root = Path(root) if root is not None else self.directory.parents[2]
        self.manifest = read_json(self.directory / "graph_manifest.json")
        if verify:
            for name, key in (("graph_schema.json", "schema_sha256"), ("graph_normalization_parameters.json", "normalization_sha256")):
                require(sha256_file(self.directory / name) == self.manifest[key], f"Graph metadata changed: {name}")
        self.schema = read_json(self.directory / "graph_schema.json")
        self.params = read_json(self.directory / "graph_normalization_parameters.json")["fitted"]
        self.config = self.manifest["configuration"]
        self.grid = grid_from_manifest(self.config)
        self.feature_folder = self.root / self.manifest["task3_relative_path"]
        manifest_path = self.feature_folder / "feature_manifest.json"
        if verify:
            require(sha256_file(manifest_path) == self.config["task3_manifest_sha256"], "Referenced Task 3 release changed")
            self._verify_input_tables()
        self.features = read_json(manifest_path)
        if verify:
            require(sha256_file(self.feature_folder / "normalization_parameters.json") ==
                    self.manifest["inputs"]["task3_metadata"]["normalization_parameters.json"]["sha256"],
                    "Frozen feature normalization changed")
            for name in ("train_features", "station_features", "temporal_features"):
                require(sha256_file(feature_path(self.feature_folder, self.features, name)) ==
                        self.features["tables"][name]["file_sha256"], f"Frozen feature table changed: {name}")
        self.frozen = read_json(self.feature_folder / "normalization_parameters.json")["tables"]
        self.stations = self._read("static/station_nodes.parquet")
        self.runs = self._read("static/train_run_index.parquet")
        self.services = self._read("static/train_service_index.parquet")
        self.index = GraphIndex(self._read("dynamic/train_node_updates.parquet"),
                                self._read("static/train_route_templates.parquet"),
                                self._read("static/station_edges.parquet"),
                                self.config["potential_interaction_window_minutes"],
                                self.config["maximum_potential_train_neighbors"])
        self.event_cutoffs = self._read("dynamic/event_cutoff_index.parquet")["cutoff_minute"].to_numpy()
        self._station_cache = lru_cache(maxsize=4)(self._station_at)
        self._service_table, self._service_keys = None, None

    def _verify_input_tables(self):
        for path, item in self.manifest["artifacts"].items():
            if not path.startswith("supervision/"):
                require(sha256_file(self.directory / path) == item["file_sha256"], f"Graph input changed: {path}")

    def _read(self, path):
        return pl.read_parquet(self.directory / path)

    def _feature(self, name):
        return pl.scan_parquet(feature_path(self.feature_folder, self.features, name))

    def minute(self, cutoff):
        if isinstance(cutoff, (int, np.integer)):
            value = int(cutoff)
        else:
            time = datetime.fromisoformat(cutoff) if isinstance(cutoff, str) else cutoff
            delta = (time - self.grid.origin).total_seconds()
            require(delta % 60 == 0, "Cutoff must be a whole candidate minute")
            value = int(delta // 60)
        require(0 <= value < self.grid.ends[-1], "Cutoff outside release grid")
        return value

    def _station_at(self, hour):
        allow = self.features["tables"]["station_features"]["feature_allowlist"]
        columns = list(dict.fromkeys(name for group in allow.values() for name in group))
        station = self._feature("station_features").filter(pl.col("cutoff_hour") == hour).sort("station_code").select(columns).collect()
        require(station["station_code"].equals(self.stations["station_code"]), "Station feature join differs from station index")
        encoded = frozen_encode(station.to_arrow(), allow, self.frozen["station_features"])
        features, names = frozen_columns(encoded, allow["categorical"])
        calendar_allow = self.features["tables"]["temporal_features"]["feature_allowlist"]
        time = self._feature("temporal_features").filter(pl.col("cutoff_hour") == hour).collect()
        calendar = frozen_encode(time.to_arrow(), calendar_allow, self.frozen["temporal_features"])
        temporal, temporal_names = frozen_columns(calendar, calendar_allow["categorical"])
        categorical = {name: encoded[name] for name in allow["categorical"]}
        categorical.update({name: np.repeat(calendar[name], len(station)) for name in calendar_allow["categorical"]})
        return {"global_index": self.stations["station_index"].to_numpy(), "identity": station["station_code"].to_numpy(),
                "x": np.column_stack([features, np.repeat(temporal, len(station), axis=0)]),
                "feature_names": names + temporal_names, "categorical": categorical,
                "validity": {name[:-9]: ~encoded[name] for name in names if name.endswith("__missing")},
                "presence": np.ones(len(station), dtype=np.bool_)}

    def _service_at(self, services, minute):
        columns = self.schema["nodes"]["train_node"]["frozen_service_continuous"]
        allow = {"continuous": columns}
        if not len(services):
            return frozen_encode(pa.table({}), allow, self.frozen["train_features"])
        if self._service_table is None:
            stats = (self._feature("train_features").select("train_number", "prediction_cutoff", *columns).collect()
                     .join(self.services.select("train_number", "service_index"), on="train_number", how="inner")
                     .with_columns((pl.col("service_index").cast(pl.Int64) * 100000
                                    + self.grid.minutes("prediction_cutoff")).alias("key")).sort("key"))
            self._service_keys = stats["key"].to_numpy()
            self._service_table = stats.select(columns).to_arrow()
        index = np.searchsorted(self._service_keys, services.astype(np.int64) * 100000 + minute, side="right") - 1
        valid = (index >= 0) & (self._service_keys[np.maximum(index, 0)] // 100000 == services)
        arrow = self._service_table.take(pa.array(np.maximum(index, 0), mask=~valid))
        return frozen_encode(arrow, allow, self.frozen["train_features"])

    def _snapshot_minute(self, cutoff, mode):
        minute = self.minute(cutoff)
        if mode == "hourly_joint":
            require(minute % 60 == 0, "Hourly graph requires a whole hour")
        elif mode == "event_driven":
            pos = np.searchsorted(self.event_cutoffs, minute)
            require(pos < len(self.event_cutoffs) and self.event_cutoffs[pos] == minute, "No arrival-event cutoff at this minute")
        else:
            raise ValueError(f"Unknown graph mode {mode}")
        return minute

    def _train_at(self, fields, minute):
        run_ids = fields["run_index"]
        known_station = self.stations["station_code"].to_numpy()[fields["station_index"]]
        current_vocabulary = self.frozen["train_features"]["categories"]["current_station_code"]
        numeric = fields | {"route_position_valid": np.isfinite(fields["route_position"]),
                            "is_origin": fields["route_position"] == 1,
                            "is_destination": fields["route_position"] == fields["scheduled_route_stops"],
                            "present": np.ones(len(run_ids), dtype=np.bool_)}
        train = encode(numeric, RUN_CONTINUOUS, self.schema["nodes"]["train_node"]["binary"], (), self.params["train_node"], len(run_ids))
        service_values = self._service_at(fields["service_index"], minute)
        service, service_names = frozen_columns(service_values, ())
        train["x"] = np.column_stack([train["x"], service])
        train["feature_names"] += service_names
        train["validity"].update({name[:-9]: ~service_values[name] for name in service_names if name.endswith("__missing")})
        train["categorical"].update(
            train_service_category=self.services["frozen_train_category"].to_numpy()[fields["service_index"]],
            current_station_category=np.array([category_index(code, current_vocabulary) for code in known_station], dtype=np.int32),
        )
        train.update(global_index=run_ids, identity=self.runs["candidate_run_id"].to_numpy()[run_ids],
                     presence=np.ones(len(run_ids), dtype=np.bool_), latest_event_minute=fields["event_minute"])
        return train

    def get_node_snapshot(self, cutoff, mode="hourly_joint", *, train_run_ids=None):
        """Read frozen node inputs only, optionally gathering a subset of active runs."""
        minute = self._snapshot_minute(cutoff, mode)
        rows = self.index.active_rows(minute)
        active = self.index.updates["run_index"][rows]
        if train_run_ids is not None:
            rows = rows[np.isin(active, train_run_ids)]
        fields = self.index.node_fields(rows, minute)
        return {"cutoff_minute": minute, "mode": mode, "active_run_indices": active,
                "train_node": self._train_at(fields, minute),
                "station_node": self._station_cache(minute // 60)}

    def get_graph_snapshot(self, cutoff, mode="hourly_joint"):
        minute = self._snapshot_minute(cutoff, mode)
        fields, relations, counts = self.index.view(minute)
        train = self._train_at(fields, minute)
        run_ids = train["global_index"]
        station = self._station_cache(minute // 60)
        return {"cutoff": self.grid.origin + timedelta(minutes=minute), "cutoff_minute": minute, "mode": mode,
                "train_node": train, "station_node": station,
                "global_to_local": {"train_node": {int(key): i for i, key in enumerate(run_ids)},
                                    "station_node": {int(key): int(key) for key in station["global_index"]}},
                "relations": {key: encode_edges(edge, key, self.params) for key, edge in relations.items()},
                "interaction_candidate_pairs": counts["candidate_pairs"]}

    def get_graph_history(self, cutoff, history_specification):
        minute = self.minute(cutoff)
        anchor = minute // 60 * 60
        branches = {}
        for name, offset, step in (("recent", 0, 60), ("daily", 1440, 1440), ("weekly", 10080, 10080)):
            count = int(history_specification.get(name, 0))
            require(count >= 0, "History lengths are nonnegative")
            points = [anchor - offset - i * step for i in range(count)]
            branches[name] = [self.get_graph_snapshot(t) for t in reversed(points) if t >= 0]
        count = int(history_specification.get("event", 0))
        require(count >= 0, "Event history length is nonnegative")
        right = np.searchsorted(self.event_cutoffs, minute, side="right")
        branches["event"] = [self.get_graph_snapshot(t, "event_driven") for t in self.event_cutoffs[max(0, right-count):right]]
        population = np.unique(np.concatenate([snap["train_node"]["global_index"] for branch in branches.values()
                                              for snap in branch] or [np.array([], dtype=np.uint32)]))
        return {"train_run_index": population, "branches": {
            name: {"snapshots": snaps, "relative_minutes": [snap["cutoff_minute"] - minute for snap in snaps],
                   "presence": np.stack([np.isin(population, snap["train_node"]["global_index"]) for snap in snaps])
                   if snaps else np.empty((0, len(population)), dtype=np.bool_)}
            for name, snaps in branches.items()
        }}

    def _supervision(self, name):
        return pl.scan_parquet(self.directory / "supervision" / (name + ".parquet"))

    def get_train_forecast_queries(self, cutoff, family):
        require(family in ("hourly_joint", "event_driven"), "Unknown forecast family")
        return self._supervision(f"{family}_train_queries").filter(pl.col("cutoff_minute") == self.minute(cutoff)).collect()

    def get_train_supervision(self, sample_ids):
        values = pl.Series("sample_id", list(sample_ids), dtype=pl.Int64)
        queries = pl.concat([self._supervision(f"{family}_train_supervision") for family in ("hourly_joint", "event_driven")])
        return queries.join(values.to_frame().lazy(), on="sample_id").sort("sample_id").collect()

    def get_station_supervision(self, cutoff, horizons=(1, 2, 3)):
        minute = self.minute(cutoff)
        require(minute % 60 == 0 and all(h in (1, 2, 3) for h in horizons), "Invalid station forecast cutoff or horizon")
        index = self._supervision("station_forecast_index").filter(
            (pl.col("cutoff_hour") == minute // 60) & pl.col("horizon_hours").is_in(list(horizons))).collect()
        grid = self.stations.select("station_index", "station_code").join(index, how="cross")
        return {view: grid.join(self._feature(name).collect(), on=["station_code", "split", "target_hour"], how="left")
                .with_columns(pl.col("target_available").fill_null(False), pl.col("eligible_observation_count").fill_null(0))
                .sort("horizon_hours", "station_index")
                for view, name in (("actual", "station_prediction_targets"), ("scheduled", "station_targets_scheduled_sensitivity"))}

    def get_hierarchical_alignment(self, cutoff, horizon):
        minute = self.minute(cutoff)
        require(minute % 60 == 0 and horizon in (1, 2, 3), "Invalid hierarchy cutoff or horizon")
        condition = (pl.col("cutoff_hour") == minute // 60) & (pl.col("horizon_hours") == horizon)
        return {"cohorts": self._supervision("hierarchical_alignment").filter(condition).collect(),
                "matches": self._supervision("hierarchical_matches").filter(condition).collect()}
