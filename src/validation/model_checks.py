"""Exercise the public framework-independent graph loader against independent expectations."""

import gc
import importlib.util
from collections import defaultdict
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import polars as pl

from src.graph_construction.graph_loader import GraphLoader

from .graph_checks import RELATIONS, RUN_STATE_FIELDS, interactions
from .release import BOUNDS, END, check, json_read


def sample_cutoffs(frame, variant):
    """Deterministic split strata and extremes, including simultaneous event updates."""
    selected = {}
    for split in BOUNDS:
        rows = frame.filter(pl.col("split") == split)
        column = rows["cutoff_minute"]
        values = {column[0], column[len(column)//2], column[-1], column[rows["active_train_nodes"].arg_min()],
                  column[rows["active_train_nodes"].arg_max()]}
        other = "available_arrivals" if variant == "event_driven" else "total_directed_edges"
        values.add(column[rows[other].arg_max()])
        selected[split] = sorted(values)
    return selected


def same(left, right, message):
    check(np.array_equal(left, right, equal_nan=True), message)


def check_encoding(block, params, raw, kind):
    for name, values in raw.items():
        v = np.asarray(values, dtype=np.float64)
        missing = np.isnan(v)
        p = params[name]
        normalized = np.where(missing, 0, (v - p["mean"]) / p["scale"]).astype(np.float32)
        matrix = block["x"] if "x" in block else block["edge_attr"]
        column = block["feature_names"].index(name)
        check(np.allclose(matrix[:, column], normalized, rtol=0, atol=2e-6),
              f"{kind} recorded normalization differs for {name}")
        same(matrix[:, block["feature_names"].index(name+"__missing")], missing, f"{kind} missing indicator differs")
        same(block["validity"][name], ~missing, f"{kind} validity mask differs")


def check_snapshot(snapshot, updates, route_by_row, station_edges, fitted):
    t = snapshot["cutoff_minute"]
    train, station, relations = (snapshot[key] for key in ("train_node", "station_node", "relations"))
    at = updates.filter((pl.col("state_start") <= t) & (pl.col("active_until") > t)).sort("run_index")
    same(train["global_index"], at["run_index"].to_numpy(), "Loaded train roster differs")
    same(train["latest_event_minute"], at["event_minute"].to_numpy(), "Loaded train availability differs")
    check(np.all(train["latest_event_minute"] < t) and np.all(t - train["latest_event_minute"] <= 360),
          "Input uses future or stale train evidence")
    same(station["global_index"], np.arange(4735), "Persistent station array differs")
    if "global_to_local" in snapshot:
        check(snapshot["global_to_local"]["train_node"] == {int(i): j for j, i in enumerate(train["global_index"])},
              "Local train mapping differs")
    sizes = {"train_node": len(at), "station_node": 4735}
    for name, block in (("train_node", train), ("station_node", station)):
        check(block["x"].shape == (sizes[name], len(block["feature_names"])) and block["x"].dtype == np.float32
              and np.isfinite(block["x"]).all(), f"{name} numeric contract differs")
        check(block["presence"].dtype == np.bool_ and block["presence"].all(), f"{name} presence mask differs")
        for values in block["categorical"].values():
            check(values.shape == (sizes[name],) and values.dtype == np.int32 and (values >= 0).all(), f"{name} categorical dtype/index")
    check(set(relations) == set(RELATIONS), "Unexpected concrete relations")
    for rel, edge in relations.items():
        ids, values = edge["edge_index"], edge["edge_attr"]
        check(ids.ndim == 2 and ids.shape[0] == 2 and ids.dtype == np.int64 and
              values.shape == (ids.shape[1], len(edge["feature_names"])) and values.dtype == np.float32 and
              np.isfinite(values).all(), f"{rel[1]} dtype/shape differs")
        for i, name in enumerate((rel[0], rel[2])):
            check((ids[i] >= 0).all() and (ids[i] < sizes[name]).all(), f"{rel[1]} endpoint out of bounds")
    same(relations[RELATIONS[0]]["edge_index"], station_edges.select("source_index", "destination_index").to_numpy().T,
         "Loaded physical connectivity differs")
    check_encoding(relations[RELATIONS[0]], fitted["connected_to"],
                   {name: station_edges[name].to_numpy() for name in ("usable_distance_km","ntrains")}, "topology")
    age = t-at["event_minute"].to_numpy()
    delay = at["latest_arrival_delay_minutes"].to_numpy()
    check_encoding(train, fitted["train_node"],
                   {name: at[name].to_numpy() for name in RUN_STATE_FIELDS} | {"observation_age_minutes": age}, "run state")
    observed = np.array([np.arange(len(at)), at["station_index"].to_numpy()], dtype=np.int64)
    same(relations[RELATIONS[1]]["edge_index"], observed, "Latest observed station edge differs")
    same(relations[RELATIONS[1]]["audit"]["source_row_number"], at["source_row_number"].to_numpy(),
         "Latest observed edge source row differs")
    check_encoding(relations[RELATIONS[1]], fitted["latest_observed_at"],
                   {"observation_age_minutes": age, "latest_arrival_delay_minutes": delay}, "observed edge")
    for forward, reverse in ((RELATIONS[1], RELATIONS[3]), (RELATIONS[2], RELATIONS[4])):
        same(relations[forward]["edge_index"][::-1], relations[reverse]["edge_index"], "An exact reverse edge differs")
        same(relations[forward]["edge_attr"], relations[reverse]["edge_attr"], "Reverse relation feature alignment differs")
    scheduled, ids, steps, numeric = [], [], [], defaultdict(list)
    for local, (row, origin) in enumerate(at.select("matched_schedule_source_row", "origin_minute").iter_rows()):
        current = route_by_row[row]
        for k in (1, 2, 3):
            dest_id = route_by_row[row][f"next_{k}_schedule_row"]
            if dest_id is not None:
                dest = route_by_row[dest_id]
                minute = None if dest["candidate_arrival_offset_minutes"] is None else origin + dest["candidate_arrival_offset_minutes"]
                scheduled.append((local, dest["station_index"], minute))
                ids.append(dest_id)
                steps.append(k)
                a, b = current["scheduled_distance_km"], dest["scheduled_distance_km"]
                numeric["conditional_arrival_offset_minutes"].append(dest["candidate_arrival_offset_minutes"])
                numeric["scheduled_lead_minutes"].append(minute-t if minute is not None else None)
                numeric["scheduled_distance_from_latest_km"].append(b-a if a is not None and b is not None else None)
                numeric["scheduled_dwell_minutes"].append(dest["scheduled_dwell_minutes"])
                numeric["scheduled_running_minutes"].append(dest["scheduled_running_minutes"])
    upcoming = relations[RELATIONS[2]]
    same(upcoming["edge_index"], np.array([(i,s) for i,s,_ in scheduled], dtype=np.int64).reshape((-1,2)).T,
         "Scheduled occurrence graph differs")
    same(upcoming["audit"]["scheduled_visit_id"], np.array(ids, dtype=np.int64), "Repeated scheduled visit identity differs")
    same(upcoming["categorical"]["station_step"], np.array(steps, dtype=np.int32), "Scheduled graph horizon differs")
    for key in fitted["scheduled_to_visit"]:
        numeric.setdefault(key, [])
    check_encoding(upcoming, fitted["scheduled_to_visit"], numeric, "upcoming edge")
    _, picked, degree = interactions(scheduled)
    both = list(picked) + [(b,a) for a,b in picked]
    same(relations[RELATIONS[5]]["edge_index"], np.asarray(both, dtype=np.int64).reshape((-1,2)).T,
         "Potential interaction selected neighbours differ")
    types = defaultdict(list)
    for a,b in both:
        gap, shared = picked[min(a,b),max(a,b)]
        for key, value in (
            ("shared_station_count", shared), ("minimum_scheduled_gap_minutes", gap),
            ("arrival_delay_difference_minutes", delay[a]-delay[b]),
            ("source_observation_age_minutes", age[a]), ("destination_observation_age_minutes", age[b]),
        ):
            types[key].append(value)
    for key in fitted["potential_interaction"]:
        types.setdefault(key, [])
    check_encoding(relations[RELATIONS[5]], fitted["potential_interaction"], types, "interaction edge")
    check(all(d <= 16 for d in degree.values()) and all(a != b for a,b in both), "Interaction cap or self-edge differs")
    return {name: sizes[name] for name in sizes} | {"edges": sum(value["edge_index"].shape[1] for value in relations.values())}


def independent_batch(snapshots):
    """Audit-only NumPy batching with independent node-type offsets."""
    nodes, edges, offsets = {}, {}, {}
    for kind in ("train_node", "station_node"):
        contributions = [snapshot[kind]["x"] for snapshot in snapshots]
        sizes = [len(value) for value in contributions]
        offsets[kind] = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
        nodes[kind] = np.concatenate(contributions, axis=0)
    for rel in RELATIONS:
        shifted, attrs = [], []
        for i, graph in enumerate(snapshots):
            edge = graph["relations"][rel]
            index = edge["edge_index"] + np.array([[offsets[rel[0]][i]], [offsets[rel[2]][i]]])
            for dim, kind in enumerate((rel[0], rel[2])):
                check(((index[dim] >= offsets[kind][i]) & (index[dim] < offsets[kind][i+1])).all(),
                      "Batch connects different graph samples")
            shifted.append(index)
            attrs.append(edge["edge_attr"])
        edges[rel] = {"edge_index": np.concatenate(shifted, axis=1), "edge_attr": np.concatenate(attrs, axis=0)}
    return nodes, edges, offsets


def difference_free(left, right):
    for kind in ("train_node", "station_node"):
        for name in ("x", "global_index", "presence"):
            same(left[kind][name], right[kind][name], f"{kind} {name} changed after target access perturbation")
    for rel, item in left["relations"].items():
        for name in ("edge_index", "edge_attr"):
            same(item[name], right["relations"][rel][name], f"{rel[1]} changed after target access perturbation")


def blocked_supervision(release, precise):
    original_scan, original_read = pl.scan_parquet, pl.read_parquet
    blocked = ("supervision", "hierarchical", "membership", "target")
    source = (release.scan("task4", "supervision/hierarchical_matches.parquet")
              .filter(pl.col("cutoff_hour")*60 > precise["cutoff_minute"]).limit(128).collect())
    check(source.height == 128, "Future hierarchy perturbation sample incomplete")
    altered = source.with_columns((pl.col("source_row_number")+2000000).alias("source_row_number"),
                                  (pl.col("arrival_delay_minutes")+987).alias("arrival_delay_minutes"))
    attempts = []

    def inject(method, lazy):
        def overridden(path, *args, **kwargs):
            if "hierarchical_matches" in str(path):
                attempts.append("future_membership")
                return altered.lazy() if lazy else altered
            return method(path,*args,**kwargs)
        return overridden

    def guard(method):
        def guarded(path, *args, **kwargs):
            text = str(path).replace("\\", "/").lower()
            check(not any(token in text.split("/")[-1] for token in blocked) and "/supervision/" not in text,
                  f"Input graph opened supervision: {path}")
            return method(path, *args, **kwargs)
        return guarded

    with patch.object(pl, "scan_parquet", guard(original_scan)), patch.object(pl, "read_parquet", guard(original_read)):
        untouched = GraphLoader(release.folders["task4"], release.root)
        difference_free(precise, untouched.get_graph_snapshot(precise["cutoff_minute"]))
        untouched.get_graph_history(precise["cutoff_minute"], {"recent": 2, "event": 1})
    del untouched
    with patch.object(pl, "scan_parquet", inject(original_scan, True)), patch.object(pl, "read_parquet", inject(original_read, False)):
        untouched = GraphLoader(release.folders["task4"], release.root)
        difference_free(precise, untouched.get_graph_snapshot(precise["cutoff_minute"]))
    check(not attempts, "Graph inputs requested the perturbed future membership")
    del untouched
    return altered.height


def perturb_future_observations(release, events, runs, updates, routes, edges, t):
    """Use isolated in-memory copies and exercise the producing graph code as the test subject."""
    from src.data_preparation.chronological_splitting import Grid
    from src.graph_construction.dynamic_graph import GraphIndex, build_updates
    from src.graph_construction.forecast_sampling import forecast_queries

    config = release.manifests["task4"]["configuration"]
    grid = Grid.from_config(config | {"splits": {name: config["splits"][name] for name in BOUNDS}})
    active = updates.filter((pl.col("state_start") <= t) & (pl.col("active_until") > t)).head(90)["run_index"]
    selected = runs.filter(pl.col("run_index").is_in(active.implode()))["candidate_run_id"]
    data = (events.filter(pl.col("candidate_run_id").is_in(selected.implode()))
            .rename({"schedule_row": "matched_schedule_source_row", "position": "route_position"}))
    future = pl.col("event_minute") >= t
    check(data.filter(future).height > 0, "Perturbation fixture lacks future observations")
    altered = data.with_columns(pl.when(future).then(pl.col("event_minute")+127).otherwise(pl.col("event_minute")).alias("event_minute"),
                                pl.when(future).then(pl.col("delay")+39).otherwise(pl.col("delay")).alias("delay"))
    left, _ = build_updates(data, routes, runs, END, 360)
    right, _ = build_updates(altered, routes, runs, END, 360)
    first, changed = GraphIndex(left, routes, edges), GraphIndex(right, routes, edges)
    points = [t-1440,t-120,t-60,t]
    for cutoff in points:
        lv, le, _ = first.view(cutoff)
        rv, re, _ = changed.view(cutoff)
        for name in ("run_index", "source_row_number", "event_minute", "observation_age_minutes", *RUN_STATE_FIELDS):
            same(lv[name], rv[name], f"Future perturbation changed earlier run state or expiry: {name}")
        for rel in RELATIONS:
            same(le[rel].index, re[rel].index, f"Future perturbation changed earlier {rel[1]}")
            for name in le[rel].values:
                same(le[rel].values[name], re[rel].values[name], f"Future perturbation changed earlier edge field {name}")
    for family in ("hourly_joint", "event_driven"):
        a, b = (forecast_queries(value, routes, runs, grid, family).filter(pl.col("cutoff_minute") <= t)
                .drop("update_index").collect() for value in (left, right))
        check(a.equals(b), f"Future observations changed earlier {family} queries")
    return {"fixture_rows": data.height, "future_rows_perturbed": data.filter(future).height,
            "runs_selected": len(selected), "earlier_comparison_cutoffs": points}


def history_audit(loader, t):
    hour = t//60*60
    result = loader.get_graph_history(t, {"recent": 3, "daily": 2, "weekly": 2, "event": 3})
    index = result["train_run_index"]
    points = {"recent": [hour-120,hour-60,hour], "daily": [hour-2880,hour-1440],
              "weekly": [hour-20160,hour-10080],
              "event": loader.event_cutoffs[loader.event_cutoffs <= t][-3:].tolist()}
    for branch, rows in result["branches"].items():
        expected = [p for p in points[branch] if p >= 0]
        check(rows["relative_minutes"] == [p-t for p in expected], f"{branch} elapsed offsets changed")
        for i, graph in enumerate(rows["snapshots"]):
            check(graph["cutoff_minute"] <= t and np.all(graph["train_node"]["latest_event_minute"] < graph["cutoff_minute"]),
                  "Temporal branch reads later events")
            same(rows["presence"][i], np.isin(index, graph["train_node"]["global_index"]), "Temporal presence or backfill differs")
            same(graph["station_node"]["global_index"], np.arange(4735), "Persistent stations moved")
    return {name: len(branch["snapshots"]) for name, branch in result["branches"].items()}


def filter_contract(snapshot, release):
    feature_schema = json_read(release.folders["task4"] / "graph_schema.json")
    frozen = json_read(release.folders["task3"] / "normalization_parameters.json")["tables"]
    forbidden = {"run_index", "station_index", "service_index", "source_row_number", "target_available", "target_mean_minutes",
                 "realized_lead_minutes", "severe_delay", "target_eligible", "future_arrival_delay_minutes",
                 "candidate_reported_actual_arrival", "candidate_reported_actual_departure", "active_until", "chronology_valid"}
    m3 = release.manifests["task3"]["tables"]
    for table, meta in m3.items():
        allowed = {x for values in meta["feature_allowlist"].values() for x in values}
        declared = {f["name"] for f in meta["schema"] if f["model_input"]}
        check(allowed == declared and not (allowed & forbidden), f"Task 3 {table} feature allowlist differs")
    node = feature_schema["nodes"]
    train_spec = node["train_node"]
    expected = set(train_spec["run_continuous"] + train_spec["frozen_service_continuous"] +
                   train_spec["missing_indicators"] + train_spec["binary"])
    result = {"nodes": {}, "relations": {}}
    station = node["station_node"]
    stat_allowed = {name for family in ("frozen_station_inputs", "frozen_calendar_inputs")
                    for role, names in station[family].items() if role != "categorical" for name in names}
    train_vocabs = {"train_service_category": frozen["train_features"]["categories"]["train_number"],
                   "current_station_category": frozen["train_features"]["categories"]["current_station_code"]}
    station_vocabs = frozen["station_features"]["categories"] | frozen["temporal_features"]["categories"]
    for kind, names, vocabs in (
        ("train_node", expected, train_vocabs), ("station_node", stat_allowed | set(station["missing_indicators"]), station_vocabs),
    ):
        block = snapshot[kind]
        fields = block["feature_names"]
        check(set(fields) == names and len(fields) == len(names) and not (names & forbidden)
              and set(block["categorical"]) == set(vocabs), f"{kind} field inventory differs")
        for name, indices in block["categorical"].items():
            check(np.isin(indices, [0,*vocabs[name].values()]).all(), f"{kind} unknown-category encoding differs")
        result["nodes"][kind] = {
            "x_shape": ["node_count", block["x"].shape[1]], "x_dtype": str(block["x"].dtype), "x_order": fields,
            "categories": {name: {"dtype": str(block["categorical"][name].dtype), "training_classes": len(vocab),
                                  "unknown_index": 0, "frozen_mapping": vocab} for name, vocab in vocabs.items()},
            "missing_indicators": [x for x in fields if x.endswith("__missing")],
            "validity_masks": sorted(block["validity"]), "presence_dtype": str(block["presence"].dtype),
            "audit_or_index": [name for name in ("global_index", "identity", "latest_event_minute") if name in block],
        }
    for spec in feature_schema["edges"]:
        rel = tuple(spec["relation"])
        edge = snapshot["relations"][rel]
        fields = edge["feature_names"]
        declared = set(spec["continuous_input_allowlist"] + spec["binary_input_allowlist"] + spec["numeric_missing_indicators"])
        check(set(fields) == declared and len(fields) == len(declared) and not (declared & forbidden),
              f"{rel[1]} field inventory differs")
        result["relations"][rel[1]] = {
            "type": list(rel), "edge_index_shape": [2, "edge_count"], "edge_index_dtype": str(edge["edge_index"].dtype),
            "edge_attr_shape": ["edge_count", edge["edge_attr"].shape[1]], "edge_attr_dtype": str(edge["edge_attr"].dtype),
            "edge_attr_order": fields, "categories": {k: str(v.dtype) for k,v in edge["categorical"].items()},
            "validity_masks": sorted(edge["validity"]), "audit_fields": sorted(edge["audit"]),
        }
    result["supervision_only"] = feature_schema["target_only"]
    return result


def timed(operation, repeats):
    values = []
    for _ in range(repeats):
        start = perf_counter()
        operation()
        values.append((perf_counter()-start)*1000)
    return {"repetitions": repeats, "median_ms": round(median(values), 3),
            "p95_ms": round(float(np.percentile(values,95)), 3)}


def loader_and_benchmark(release, updates, routes, edges, hourly, event):
    loader = GraphLoader(release.folders["task4"], release.root)
    routes_map = {row["schedule_row_number"]: row for row in routes.iter_rows(named=True)}
    fitted = json_read(release.folders["task4"] / "graph_normalization_parameters.json")["fitted"]
    strata = {"hourly_joint": sample_cutoffs(hourly, "hourly_joint"), "event_driven": sample_cutoffs(event, "event_driven")}
    larger = {}
    for mode, partitions in strata.items():
        for t in sorted({t for values in partitions.values() for t in values}):
            snapshot = loader.get_graph_snapshot(t, mode)
            sizes = check_snapshot(snapshot, updates, routes_map, edges, fitted)
            if not larger or sizes["edges"] > larger["edges"]:
                larger = sizes | {"cutoff_minute": t, "mode": mode}
    t = BOUNDS["train"][0] + 180
    reference = loader.get_graph_snapshot(t)
    empty = loader.get_graph_snapshot(0)
    check(empty["train_node"]["x"].shape[0] == 0 and empty["relations"][RELATIONS[5]]["edge_index"].shape == (2,0),
          "Empty graph contract differs")
    history = {str(point): history_audit(loader, point) for point in (0, BOUNDS["train"][0], BOUNDS["validation"][0], BOUNDS["test"][0]+1)}
    perturbed_memberships = blocked_supervision(release, reference)
    contract = filter_contract(reference, release)
    queries = loader.get_train_forecast_queries(t, "hourly_joint")
    check(set(queries["run_index"]).issubset(reference["global_to_local"]["train_node"])
          and queries["target_station_index"].max() < 4735, "Forecast target-to-node indices differ")
    labels = loader.get_train_supervision(queries["sample_id"].head(128))
    check(labels.height == 128 and "target_available" not in queries.columns, "Public input and target APIs overlap")
    station = loader.get_station_supervision(t)
    for frame in station.values():
        check(frame.height == 4735*3 and frame.filter(~pl.col("target_available"))["target_mean_minutes"].is_null().all(),
              "Station unobserved target encoded as zero")
    cohorts = loader.get_hierarchical_alignment(t,1)
    check(not cohorts["cohorts"].is_empty(), "Hierarchy public loader empty at verified sample")
    pair = [empty, reference, loader.get_graph_snapshot(t+60)]
    batch = independent_batch(pair)
    contract["batch_test"] = {"snapshots": len(pair), "node_totals": {k: len(v) for k,v in batch[0].items()},
                              "edge_totals": {k[1]: v["edge_index"].shape[1] for k,v in batch[1].items()},
                              "strategy": "Offset source and destination independently by cumulative nodes of their own type."}
    normalized_bytes = sum(frame["x"].nbytes + frame["global_index"].nbytes
                           + sum(col.nbytes for col in frame["categorical"].values())
                           + sum(col.nbytes for col in frame["validity"].values()) + frame["presence"].nbytes
                           for frame in (reference["train_node"], reference["station_node"]))
    normalized_bytes += sum(frame["edge_index"].nbytes + frame["edge_attr"].nbytes +
                            sum(col.nbytes for col in frame["categorical"].values()) +
                            sum(col.nbytes for col in frame["validity"].values()) for frame in reference["relations"].values())
    next_event = next(int(x) for x in loader.event_cutoffs if t < x < t+60)
    del batch
    gc.collect()
    benchmarks = {
        "loader_initialization_new_instance_with_hashes": timed(lambda: GraphLoader(release.folders["task4"], release.root), 3),
        "warm_hourly_snapshot": timed(lambda: loader.get_graph_snapshot(t), 9),
        "event_snapshot_same_station_hour": timed(lambda: loader.get_graph_snapshot(next_event, "event_driven"), 9),
        "recent_three_snapshots": timed(lambda: loader.get_graph_history(t, {"recent":3}), 4),
        "aligned_daily_and_weekly": timed(lambda: loader.get_graph_history(t, {"daily":1,"weekly":1}), 4),
        "train_supervision_128_keys": timed(lambda: loader.get_train_supervision(queries["sample_id"].head(128)), 5),
        "station_supervision_three_horizons_two_views": timed(lambda: loader.get_station_supervision(t), 5),
        "hierarchical_alignment_one_horizon": timed(lambda: loader.get_hierarchical_alignment(t,1), 5),
        "three_sample_array_batch": timed(lambda: independent_batch(pair), 9),
    }
    cache = loader._station_cache.cache_info()
    available = {pkg: importlib.util.find_spec(pkg) is not None for pkg in ("torch", "torch_geometric")}
    return contract, {"sampling_strata": strata,
                      "sample_counts": {mode: len({t for points in split.values() for t in points}) for mode,split in strata.items()},
                      "largest_sampled_graph": larger, "separate_temporal_branches": history,
                      "supervision_reads_blocked": True, "future_memberships_perturbed": perturbed_memberships, "latency": benchmarks,
                      "cache": {"station_lru_size": cache.maxsize, "hits": cache.hits, "misses": cache.misses,
                                "service_table": "Lazy first use, kept in memory per loader",
                                "cold_definition": "New loader instance with file hashes. OS disk cache may be warm."},
                      "reference_normalized_array_bytes": normalized_bytes, "optional_frameworks": available}
