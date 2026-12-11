"""Stage, validate and reproduce the approved dynamic graph release."""

import hashlib
import importlib.util
import json
import logging
import platform
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from src.data_preparation.chronological_splitting import Grid
from src.data_preparation.feature_validation import require
from src.data_preparation.preprocessing import process_peak_rss, write_json
from src.data_preparation.source_loader import sha256_file
from src.data_preparation.target_construction import candidate_run_id
from src.data_preparation.train_features import HISTORY_COLUMNS, history_events

from .dynamic_graph import CONNECTED, INTERACTION, RELATIONS, RUN_CONTINUOUS, GraphIndex, build_updates, successor_columns
from .expiration_diagnostic import counts_summary, exposures
from .forecast_sampling import FAMILIES, forecast_queries, forecast_summary, join_labels
from .graph_loader import GraphLoader
from .graph_normalization import EDGE_FIELDS, edge_statistics_key, finish_fit, fit_section, graph_schema
from .graph_validation import feature_path, verify_graph_inputs
from .hierarchical_alignment import alignment, reconcile_alignment
from .static_graph import route_templates, service_index, station_connectivity


LOG = logging.getLogger(__name__)
SECTIONS = ("static", "dynamic", "supervision")


def fingerprint(path):
    with pq.ParquetFile(path) as parquet:
        schema = parquet.schema_arrow
        digest = hashlib.sha256(schema.serialize())
        rows = 0
        for batch in parquet.iter_batches(batch_size=32768):
            digest.update(batch.serialize())
            rows += batch.num_rows
        require(rows == parquet.metadata.num_rows, f"Parquet footer differs: {path.name}")
    return {"rows": rows, "bytes": path.stat().st_size, "file_sha256": sha256_file(path),
            "logical_sha256": digest.hexdigest(),
            "schema": [{"name": f.name, "type": str(f.type), "nullable": f.nullable} for f in schema]}


def check_snapshot(fields, relations, nstations, cutoff, cap):
    n = len(fields["run_index"])
    dimensions = {"train_node": n, "station_node": nstations}
    require(n == len(np.unique(fields["run_index"])) and np.all(fields["event_minute"] < cutoff)
            and np.all(fields["active_until"] > cutoff), "Noncausal or duplicate active run state")
    for relation, edges in relations.items():
        index = edges.index
        require(index.shape == (2, index.shape[1]) and all(len(value) == index.shape[1] for value in edges.values.values()),
                f"Misaligned edge attributes in {relation[1]}")
        if index.size:
            require(index.min() >= 0 and index[0].max() < dimensions[relation[0]]
                    and index[1].max() < dimensions[relation[2]], f"Out-of-range relation endpoint in {relation[1]}")
    r5 = relations[INTERACTION].index
    if r5.size:
        require(np.max(np.bincount(r5[0], minlength=n)) <= cap and not np.any(r5[0] == r5[1]), "Invalid R5 degree or self-edge")
        require(np.array_equal(r5[:, :r5.shape[1] // 2], r5[::-1, r5.shape[1] // 2:]), "R5 reverses differ")


def replay_hourly(engine, updates, station_edges, grid, config):
    rows, hist = [], {}
    fitted = {"train_node": {}, **{edge_statistics_key(rel): {} for rel in RELATIONS}}
    original_edges = station_edges.unique("source_row_number", maintain_order=True).sort("source_row_number")
    continuous = EDGE_FIELDS[CONNECTED][0]
    fit_section(fitted[CONNECTED[1]], {k: original_edges[k].to_numpy() for k in continuous}, continuous)
    for cutoff, split in grid.cutoff_index().select((pl.col("cutoff_hour").cast(pl.Int32) * 60).alias("minute"), "split").iter_rows():
        fields, edges, counts = engine.view(cutoff)
        check_snapshot(fields, edges, 4735, cutoff, config["maximum_potential_train_neighbors"])
        unique = hist.setdefault(split, Counter())
        unique.update(int(degree) for degree in counts["degrees"])
        row = {"cutoff_minute": cutoff, "cutoff_hour": cutoff // 60, "split": split,
               "active_train_nodes": len(fields["run_index"]), "station_nodes": 4735,
               "interaction_candidates": counts["candidate_pairs"], "interaction_pairs_retained": counts["retained_pairs"],
               "interaction_pairs_dropped": counts["candidate_pairs"] - counts["retained_pairs"],
               "isolated_interaction_train_nodes": int(np.sum(counts["degrees"] == 0))}
        for relation, edge in edges.items():
            row[f"edge_count_{relation[1]}"] = edge.index.shape[1]
        row["total_directed_edges"] = sum(row[f"edge_count_{rel[1]}"] for rel in RELATIONS)
        rows.append(row)
        if split == "train":
            for relation in (RELATIONS[1], RELATIONS[2], INTERACTION):
                fit_section(fitted[relation[1]], edges[relation].values, EDGE_FIELDS[relation][0])
            fit_section(fitted["train_node"], fields, ("observation_age_minutes",))
    fixed = [name for name in RUN_CONTINUOUS if name != "observation_age_minutes"]
    values = updates.filter((pl.col("state_start") < grid.ends[1]) & (pl.col("active_until") > grid.ends[0]))
    fit_section(fitted["train_node"], {key: values[key].to_numpy() for key in fixed}, fixed)
    table = pl.DataFrame(rows).with_columns(grid.timestamp("cutoff_minute").alias("prediction_cutoff"))
    return table, finish_fit(fitted), {split: {str(k): v for k, v in sorted(counts.items())} for split, counts in hist.items()}


def assert_state_and_label_integrity(updates, terminals, events, queries, labels, task3, grid):
    schedule_order = updates.with_columns(pl.col("active_until").shift(1).over("run_index").alias("_previous_end"))
    require(schedule_order.filter((pl.col("state_start") > pl.col("active_until")) |
                                  (pl.col("state_start") < pl.col("_previous_end")) |
                                  (pl.col("state_start") != pl.col("event_minute") + 1) |
                                  (pl.col("active_until") - pl.col("event_minute") > 361)).is_empty(),
            "Run state overlaps or exceeds approved evidence")
    after_terminal = updates.join(terminals.select("run_index", "deactivation_cutoff_minute"), on="run_index", how="inner")
    require(after_terminal.filter(pl.col("active_until") > pl.col("deactivation_cutoff_minute")).is_empty(),
            "Updates outlive known terminal evidence")
    base = queries.select("sample_id", "split", "cutoff_minute", "candidate_run_id", "target_schedule_row", "target_station_code")
    counts = base.select(pl.len().alias("rows"), pl.col("sample_id").n_unique().alias("unique")).collect().row(0)
    require(counts[0] == counts[1] == labels.select(pl.len()).collect().item(), "Duplicate forecast query or missing mask row")
    actual = (base.join(labels.filter("target_available"), on="sample_id")
              .join(task3.select("source_row_number", "target_candidate_eligible", pl.col("split").alias("source_split"),
                                 pl.col("station_code").alias("source_station"), pl.col("candidate_run_id").alias("source_run"),
                                 pl.col("matched_schedule_source_row").alias("source_visit"),
                                 pl.col("arrival_delay_minutes").alias("original_arrival"),
                                 pl.col("departure_delay_minutes").alias("original_departure")), on="source_row_number", validate="m:1"))
    issues = actual.filter(~pl.col("target_candidate_eligible") | (pl.col("split") != pl.col("source_split"))
                           | (pl.col("target_schedule_row") != pl.col("source_visit")) | (pl.col("candidate_run_id") != pl.col("source_run"))
                           | (pl.col("target_station_code") != pl.col("source_station"))
                           | (pl.col("arrival_delay_minutes") != pl.col("original_arrival"))
                           | (pl.col("departure_delay_minutes") != pl.col("original_departure"))
                           | (grid.minutes("candidate_reported_actual_arrival") <= pl.col("cutoff_minute"))
                           | pl.col("independent_departure_provenance")).select(pl.len()).collect().item()
    require(issues == 0, "Train labels, exact occurrence or chronology changed")
    require(actual.select(pl.len()).collect().item() == labels.filter("target_available").select(pl.len()).collect().item(),
            "A supervised forecast failed original-visit reconciliation")
    across = actual.group_by("source_row_number").agg(pl.col("split").n_unique().alias("n")).filter(pl.col("n") > 1)
    require(across.select(pl.len()).collect().item() == 0, "A supervised target appears in multiple splits")


def stage_build(stage, root, feature_dir, manifest, fit, config, inputs):
    started = perf_counter()
    timings = {}
    grid = Grid.from_config(config)
    for subdir in SECTIONS:
        (stage / subdir).mkdir()

    def save(path, table):
        LOG.info("Writing %s", path)
        begin = perf_counter()
        path = stage / path
        if isinstance(table, pl.LazyFrame):
            table.sink_parquet(path, compression="zstd", row_group_size=32768, maintain_order=True)
        else:
            table.write_parquet(path, compression="zstd", row_group_size=32768)
        timings[path.stem] = round(perf_counter() - begin, 3)
        return pl.scan_parquet(path)

    feature = lambda name: pl.scan_parquet(feature_path(feature_dir, manifest, name))
    begin = perf_counter()
    task2 = root / "data/interim/rstgcn_v1"
    observations = pl.read_parquet(task2 / "train_observations.parquet", columns=HISTORY_COLUMNS)
    schedules = pl.read_parquet(task2 / "train_schedules.parquet")
    stations, edges, components = station_connectivity(feature("spatial_features").collect(), feature("topology_features").collect())
    services = service_index(observations, schedules, fit["tables"]["train_features"]["categories"]["train_number"])
    routes = successor_columns(route_templates(schedules, feature("route_features").collect(), services, stations))
    runs = (observations.select("train_number", "date_key_raw").unique().with_columns(candidate_run_id())
            .sort("candidate_run_id").with_row_index("run_index")
            .join(services.select("train_number", "service_index"), on="train_number", validate="m:1", maintain_order="left"))
    require((stations.height, edges.height, services.height, routes.height, runs.height) == (4735, 18672, 3892, 85055, 57485),
            "Static graph identity counts differ")
    timings["static_preparation"] = round(perf_counter() - begin, 3)
    for name, records in (("station_nodes", stations), ("station_edges", edges), ("train_service_index", services),
                          ("train_route_templates", routes), ("train_run_index", runs)):
        save(f"static/{name}.parquet", records)

    begin = perf_counter()
    arrivals = history_events(observations, routes, grid, "arrival")
    require(arrivals.height == 1182876, "Eligible arrival stream differs from Task 3")
    updates, terminals = build_updates(arrivals, routes, runs, grid.ends[-1], config["activation"]["stale_expiration"])
    del observations, schedules
    at = (arrivals.with_columns((pl.col("event_minute") + 1).alias("cutoff_minute"))
          .filter(pl.col("cutoff_minute") < grid.ends[-1]).group_by("cutoff_minute")
          .agg(pl.len().alias("available_arrivals"), pl.col("candidate_run_id").n_unique().alias("affected_runs"))
          .sort("cutoff_minute"))
    active = exposures(updates["state_start"].to_numpy(), updates["active_until"].to_numpy(), 0, grid.ends[-1])
    at = at.with_columns(pl.Series("active_train_nodes", active[at["cutoff_minute"].to_numpy()]),
                         grid.timestamp("cutoff_minute").alias("prediction_cutoff"),
                         grid.split_name(grid.split_id("cutoff_minute")).alias("split"))
    timings["run_state_preparation"] = round(perf_counter() - begin, 3)
    save("dynamic/train_node_updates.parquet", updates)
    save("dynamic/terminal_updates.parquet", terminals)
    save("dynamic/event_cutoff_index.parquet", at)
    save("dynamic/station_feature_index.parquet", grid.cutoff_index())

    begin = perf_counter()
    LOG.info("Replaying and validating all 720 hourly graph snapshots")
    hour, normalization, degree = replay_hourly(GraphIndex(updates, routes, edges), updates, edges, grid, config)
    timings["hourly_sparse_validation_and_fit"] = round(perf_counter() - begin, 3)
    save("graph_snapshot_index.parquet", hour)
    split_hourly = (hour.group_by("split").agg(
        pl.len().alias("hourly_cutoffs"), pl.col("active_train_nodes").mean().alias("mean_active_train_nodes"),
        pl.col("active_train_nodes").max().alias("max_active_train_nodes"),
        pl.col("total_directed_edges").max().alias("max_directed_edges"),
        pl.col("interaction_candidates", "interaction_pairs_retained", "interaction_pairs_dropped",
               "isolated_interaction_train_nodes").sum(),
        *[pl.col(f"edge_count_{relation[1]}").sum() for relation in RELATIONS]).sort("split").to_dicts())
    event_by_split = at.group_by("split").agg(pl.len().alias("event_cutoffs"),
                                                pl.col("active_train_nodes").mean().alias("mean_active_train_nodes"),
                                                pl.col("active_train_nodes").max().alias("max_active_train_nodes")).sort("split").to_dicts()

    LOG.info("Issuing forecast queries before joining retrospective outcomes")
    targets = feature("train_prediction_targets")
    saved, outcomes, summaries = {}, {}, {}
    for family in FAMILIES:
        saved[family] = save(f"supervision/{family}_train_queries.parquet", forecast_queries(updates, routes, runs, grid, family))
        outcomes[family] = save(f"supervision/{family}_train_supervision.parquet", join_labels(saved[family], targets, arrivals, grid))
        summaries[family] = forecast_summary(saved[family], outcomes[family])
    begin = perf_counter()
    assert_state_and_label_integrity(updates, terminals, arrivals, pl.concat(list(saved.values())), pl.concat(list(outcomes.values())), targets, grid)
    timings["forecast_readback_validation"] = round(perf_counter() - begin, 3)
    del updates, terminals, arrivals

    LOG.info("Reconciling original station targets and hierarchical membership")
    intervals = save("supervision/station_forecast_index.parquet", feature("station_target_intervals").sort("cutoff_hour", "horizon_hours"))
    station_targets = pl.concat([feature(table).with_columns(pl.lit(view).alias("view"))
                                 for view, table in (("actual", "station_prediction_targets"),
                                                     ("scheduled", "station_targets_scheduled_sensitivity"))])
    aligned, matches = alignment(saved["hourly_joint"], outcomes["hourly_joint"], intervals,
                                 feature("hierarchical_target_membership"), station_targets)
    alignment_table = save("supervision/hierarchical_alignment.parquet", aligned)
    match_table = save("supervision/hierarchical_matches.parquet", matches)
    hierarchy = reconcile_alignment(alignment_table, match_table)
    scheduled = next(row for row in hierarchy["views"] if row["view"] == "scheduled")
    require(scheduled["station_horizon_targets"] == 1542449, "Scheduled sensitivity station-horizon cohort changed")

    LOG.info("Fingerprinting staged Parquet release")
    begin = perf_counter()
    artifacts = {path.relative_to(stage).as_posix(): fingerprint(path) for path in sorted(stage.rglob("*.parquet"))}
    timings["logical_readback"] = round(perf_counter() - begin, 3)
    schema = graph_schema(manifest)
    normalization_file = {
        "fit_partition": "train", "fitted": normalization,
        "training_weighting": {
            "train_node_fixed": "Once per eligible run state whose active interval overlaps training",
            "train_node_age": "Once per active run at each training hourly cutoff",
            "connected_to": "Once per unique released topology record, identical for both directions",
            "latest_observed_at": "Once per edge per training hourly cutoff, reused for reverse",
            "scheduled_to_visit": "Once per occurrence edge per training hourly cutoff, reused for reverse",
            "potential_interaction": "Once per directed retained edge per training hourly cutoff",
        },
        "frozen_task3_normalization_sha256": inputs["task3_metadata"]["normalization_parameters.json"]["sha256"],
        "missing": "training mean then zero after scaling plus feature-specific missing indicator",
    }
    write_json(stage / "graph_schema.json", schema)
    write_json(stage / "graph_normalization_parameters.json", normalization_file)
    stats = {"static_components": components, "hourly_by_split": split_hourly, "event_by_split": event_by_split,
             "interaction_degree_by_split": degree, "forecasts": summaries, "hierarchical": hierarchy,
             "hourly_graph_size": counts_summary(hour["total_directed_edges"].to_numpy()),
             "hourly_active_train_counts": counts_summary(hour["active_train_nodes"].to_numpy())}
    output = {
        "graph_version": config["graph_version"], "dataset_version": config["dataset_version"], "configuration": config,
        "inputs": inputs, "task3_relative_path": feature_dir.relative_to(root).as_posix(),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "polars": pl.__version__, "pyarrow": pa.__version__},
        "artifacts": artifacts, "schema_sha256": sha256_file(stage / "graph_schema.json"),
        "normalization_sha256": sha256_file(stage / "graph_normalization_parameters.json"),
        "node_types": ["train_node", "station_node"], "relations": [list(rel) for rel in RELATIONS],
        "indexing": "Persistent lexical station and service indices. Lexical release run IDs, active nodes locally compacted at each cutoff.",
        "snapshot_semantics": "Hourly joint and indexed arrival-event query modes. One shared topology and cutoff-local run state deltas.",
        "temporal_history": "Separate recent, daily, weekly and event branches with explicit minute offsets and run presence.",
        "train_sampling": "Next three supported static visit occurrences from latest eligible run state. Label availability separate.",
        "hierarchy": "Exact same-cutoff and same-visit membership per view. Direct consistency requires full-cohort coverage.",
        "availability": "Assumed candidate event minute strictly before cutoff. Run date, timetable, and topology historically unverified.",
        "strict_historical_forecasting_eligible": 0, "future_target_membership_used_in_inputs": False,
        "independent_departure_supervision": False, "potential_interactions_are_inferred_proxies": True,
        "external_datasets": [], "model_training_performed": False,
        "optional_frameworks": {name: importlib.util.find_spec(name) is not None for name in ("torch", "torch_geometric")},
    }
    write_json(stage / "graph_manifest.json", output)
    runtime = {"wall_seconds": round(perf_counter() - started, 3), "per_stage_seconds": timings, "process_peak_rss_bytes": process_peak_rss()}
    return output, stats, runtime, normalization_file


def smoke_loader(stage, root):
    begin = perf_counter()
    loader = GraphLoader(stage, root, verify=True)
    start = perf_counter()
    t = loader.grid.ends[0]
    empty = loader.get_graph_snapshot(0)
    require(empty["train_node"]["x"].shape[0] == 0 and empty["relations"][INTERACTION]["edge_index"].shape == (2, 0),
            "Empty graph smoke failed")
    hour = loader.get_graph_snapshot(t)
    snapshot_s = perf_counter() - start
    event = next(int(minute) for minute in loader.event_cutoffs if minute > t and minute % 60)
    start = perf_counter()
    event_snapshot = loader.get_graph_snapshot(event, "event_driven")
    event_s = perf_counter() - start
    require(np.all(event_snapshot["train_node"]["latest_event_minute"] < event), "Event snapshot read future evidence")
    start = perf_counter()
    history = loader.get_graph_history(t + 120, {"recent": 2, "daily": 1, "weekly": 1})
    history_s = perf_counter() - start
    require(all(all(delta <= 0 for delta in branch["relative_minutes"]) for branch in history["branches"].values()), "Future history")
    require(hour["station_node"]["x"].shape[0] == 4735 and hour["train_node"]["x"].shape[0] > 0, "Invalid snapshot node counts")
    for graph in (empty, hour, event_snapshot):
        for block in (*graph["relations"].values(), graph["train_node"], graph["station_node"]):
            values = block.get("edge_attr", block.get("x"))
            require(np.isfinite(values).all(), "Nonfinite loader inputs")
    query = loader.get_train_forecast_queries(t, "hourly_joint")
    require(not query.is_empty() and "target_available" not in query.columns, "Forecast availability leaked into inputs")
    require(loader.get_train_supervision(query["sample_id"].head(5)).height == 5, "Cannot join supervision by sample key")
    station = loader.get_station_supervision(t)
    require(station["actual"].height == 4735 * 3 and station["actual"].filter(~pl.col("target_available"))["target_mean_minutes"].null_count()
            == station["actual"].filter(~pl.col("target_available")).height, "Empty station target semantics changed")
    require(not loader.get_hierarchical_alignment(t, 1)["cohorts"].is_empty(), "Hierarchy loader missing eligible groups")
    return {"elapsed_seconds": round(perf_counter() - begin, 3), "empty_and_first_hour_seconds": round(snapshot_s, 3),
            "event_snapshot_seconds": round(event_s, 3), "four_snapshot_history_seconds": round(history_s, 3)}


def clean_generated_stage(stage, parent):
    if not stage.exists():
        return
    require(stage.resolve() == stage and stage.parent == parent and stage.name.startswith(".dhstgn-graph-stage-"),
            "Unexpected temporary graph output path")
    for path in stage.iterdir():
        require(not path.is_symlink(), f"Unexpected staging link {path}")
        if path.is_dir():
            require(path.name in SECTIONS, f"Unexpected staging subdirectory {path}")
            for file in path.iterdir():
                require(file.is_file() and not file.is_symlink() and file.suffix == ".parquet", f"Unexpected temporary artifact {file}")
                file.unlink()
            path.rmdir()
        else:
            require(path.suffix in {".json", ".parquet"}, f"Unexpected staging file {path}")
            path.unlink()
    stage.rmdir()


def production(root, config, test_gate):
    require(config["activation"]["stale_expiration"] == 360, "Production requires the approved six-hour cap")
    parent = (root / "data/graphs").resolve(strict=True)
    require(parent.is_relative_to(root), "Graph output must stay within the repository")
    destination = parent / config["dataset_version"]
    require(not destination.exists(), "Graph release already exists")
    feature_dir, task3, fit, before = verify_graph_inputs(root, config)
    pretests = test_gate()
    stages, durations = [], []
    started = perf_counter()
    try:
        baseline = None
        for i in (1, 2):
            LOG.info("Starting graph materialization %d of 2", i)
            stage = Path(tempfile.mkdtemp(prefix=".dhstgn-graph-stage-", dir=parent))
            stages.append(stage)
            manifest, stats, runtime, normal = stage_build(stage, root, feature_dir, task3, fit, config, before)
            logical = ({key: (value["rows"], value["logical_sha256"], value["schema"])
                        for key, value in manifest["artifacts"].items()}, stats, normal)
            if baseline is None:
                baseline, first = logical, manifest
                LOG.info("Testing public loader interfaces against the first stage")
                smoke = smoke_loader(stages[0], root)
            else:
                different_tables = [key for key, item in logical[0].items() if baseline[0].get(key) != item]
                different_stats = [key for key, item in logical[1].items() if baseline[1].get(key) != item]
                different_fits = [key for key, item in logical[2]["fitted"].items() if baseline[2]["fitted"].get(key) != item]
                require(baseline == logical, f"Graph determinism differed in tables {different_tables}, "
                        f"statistics {different_stats}, or fitted groups {different_fits}")
            durations.append(runtime)
        posttests = test_gate()
        _, _, _, after = verify_graph_inputs(root, config)
        require(after == before, "Immutable input hashes changed")
        first["deterministic_rerun"] = True
        write_json(stages[0] / "graph_manifest.json", first)
        result = {
            "status": "published", "graph_manifest": first, "statistics": stats,
            "repeatable_logical_builds": True, "normalization": normal, "loader_validation": smoke,
            "tests": {"before": pretests, "after": posttests}, "inputs_before": before, "inputs_after": after,
            "runs": durations, "total_wall_seconds": round(perf_counter() - started, 3), "peak_process_rss_bytes": process_peak_rss(),
        }
        json.dumps(result, allow_nan=False)
        require(not destination.exists(), "A graph release appeared during staging")
        stages[0].rename(destination)
        return result
    finally:
        for stage in stages:
            clean_generated_stage(stage, parent)
