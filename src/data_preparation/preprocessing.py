"""Materialize, fully reconcile, repeat and publish the pinned RSTGCN tables."""

import ctypes
import json
import logging
import platform
import sys
import tempfile
from itertools import islice
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .preprocessing_validation import FINGERPRINT_BATCH_ROWS, ensure_equal, validate_table
from .quality_validation import observation_records, topology_records
from .route_alignment import schedule_records
from .schema_validation import SCHEMAS
from .source_loader import inspect_sources, sha256_file


LOG = logging.getLogger(__name__)
MANIFEST = "preprocessing_manifest.json"
OUTPUT_FILENAMES = {f"{table}.parquet" for table in SCHEMAS} | {MANIFEST}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=_iso) + "\n", encoding="utf-8")


def _iso(value):
    return value.isoformat()


def read_config(root):
    source_manifest = json.loads((root / "configs/source_manifest.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((root / "configs/preprocessing.yaml").read_text(encoding="utf-8"))
    ensure_equal(config["dataset_version"], "rstgcn_v1", "Dataset schema version")
    ensure_equal(config["forecasting"], {"input_columns": [], "split_status": "provisional"}, "Forecast contract")
    ensure_equal(config["candidate_time"], {
        "origin_date_key_is_assumed": True,
        "basis": "Asia/Kolkata local wall time",
        "exclude_unverified_whole_delay_days": True,
        "verified_event_timestamps_available": False,
        "observation_availability_timestamps_available": False,
    }, "Candidate time and evidence policy")
    batch_size = config["batch_rows"]
    if type(batch_size) is not int or not 1 <= batch_size <= 65536:
        raise ValueError("batch_rows must be an integer between 1 and 65536")
    return source_manifest, config


def write_parquet(path, rows, schema, batch_rows, compression):
    records = iter(rows)
    with pq.ParquetWriter(path, schema, compression=compression) as writer:
        while batch := list(islice(records, batch_rows)):
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))


def process_peak_rss():
    if sys.platform == "win32":
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                *((name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                )),
            ]

        get_process = ctypes.WinDLL("kernel32", use_last_error=True).GetCurrentProcess
        get_process.restype = ctypes.c_void_p
        measure = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        measure.argtypes = [ctypes.c_void_p, ctypes.POINTER(ProcessMemoryCounters), ctypes.c_ulong]
        measure.restype = ctypes.c_int
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not measure(get_process(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.PeakWorkingSetSize

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def architecture_hash(root, source_manifest):
    digest = sha256_file(root / "docs/DH-STGN_Architecture.webp")
    ensure_equal(digest, source_manifest["architecture_sha256"], "Approved architecture SHA-256")
    return digest


def validate_release(tables, topology, manifest):
    expected = manifest["expected_release_counts"]
    observations = tables["train_observations"]
    stats = observations["observations"]
    stations = tables["station_metadata"]
    edges = tables["railway_topology"]
    actual = {
        "observations": observations["rows"],
        "schedule_rows": tables["train_schedules"]["rows"],
        "mapped_stations": stations["rows"],
        "zones": len(stations["value_counts"]["station_zone"]),
        "topology_rows": edges["rows"],
        **{key: stats[key] for key in ("train_date_groups", "train_identifiers", "train_identifiers_with_leading_zero",
                                      "unmapped_observation_stations", "literal_nan_observations")},
    }
    ensure_equal(actual, expected, "Pinned release counts and identity checks")
    ensure_equal(stats["mapped_observation_station_identifiers"], stations["rows"], "Observed mapped station coverage")
    ensure_equal(stats["both_reported_labels_equal"], observations["rows"], "Released label equality")
    ensure_equal(sorted(stations["released_component_sizes"].values(), reverse=True), [4727, 6, 2], "Released components")
    ensure_equal(topology, {
        "schedule_pairs_absent_from_topology": 0,
        "topology_pairs_absent_from_schedule": 0,
        "unique_released_unordered_pairs": 9336,
    }, "Released topology pair reconciliation")
    edge_masks = edges["mask_distributions"]
    for name in ("mapped_endpoints", "released_connectivity_eligible", "ntrains_matches_schedule_passages"):
        ensure_equal(edge_masks[name]["true"]["rows"], edges["rows"], f"Topology {name}")
    ensure_equal(edge_masks["valid_topology_distance"]["false"]["rows"], 5, "Nonpositive released distances")
    masks = observations["mask_distributions"]
    for name in ("independent_departure_provenance", "observation_availability_verified", "strict_historical_forecasting_eligible"):
        ensure_equal(masks[name]["false"]["rows"], observations["rows"], f"Release evidence mask {name}")
    for name in ("verified_actual_arrival_timestamp", "verified_actual_departure_timestamp",
                 "arrival_observation_available_at", "departure_observation_available_at"):
        ensure_equal(observations["column_null_counts"][name], observations["rows"], f"Evidence timestamp {name}")
    for event in ("arrival", "departure"):
        label = stats["reported_labels"][event]
        ensure_equal({key: label[key] for key in ("min_minutes", "max_minutes", "zero", "at_least_24h", "null")},
                     {"min_minutes": 0, "max_minutes": 4336, "zero": 458792, "at_least_24h": 185, "null": 0},
                     f"Preserved {event} label distribution")
        ensure_equal(masks[f"{event}_zero_label_clock_plus_one"]["true"]["rows"], 59262, f"{event} clock-residual evidence")
    ensure_equal(observations["value_counts"]["route_alignment_status"],
                 {"matched": 1261530, "station_absent_from_train": 62, "ambiguous_visit": 1070, "clock_mismatch": 19663},
                 "Released unique-clock alignment")
    first_reasons = stats["timing_exclusions_first_reason"]
    ensure_equal(sum(reason["rows"] for reason in first_reasons.values()), observations["rows"],
                 "Mutually exclusive timing reasons cover every row")
    ensure_equal(first_reasons["eligible"]["rows"], masks["retrospective_arrival_timing_eligible"]["true"]["rows"],
                 "Timing eligibility versus first-reason counter")


def build_stage(stage, root, source_manifest, config, run_number):
    started = perf_counter()
    architecture_before = architecture_hash(root, source_manifest)
    sources, before = inspect_sources(root / "data/raw", source_manifest)
    release_id = source_manifest["release_id"]
    LOG.info("Run %d verified five raw sources and the architecture fingerprint", run_number)
    zones = sources["station_zones"].station_zones()
    schedules, visit_index, passages = schedule_records(sources["schedule"], zones)
    edges, stations, topology = topology_records(sources["topology"], zones, passages)
    tables = {
        "train_schedules": schedules, "station_metadata": stations, "railway_topology": edges,
        "train_observations": observation_records(sources["observations"], release_id, zones, visit_index),
    }
    logical, files = {}, {}
    for name, records in tables.items():
        filename = f"{name}.parquet"
        path = stage / filename
        LOG.info("Run %d writing %s", run_number, filename)
        write_parquet(path, records, SCHEMAS[name], config["batch_rows"], config["compression"])
        LOG.info("Run %d reconciling %s against its raw source", run_number, filename)
        logical[name], files[filename] = validate_table(path, name, sources, release_id)
        LOG.info("Run %d verified %s rows in %s", run_number, f"{logical[name]['rows']:,}", filename)

    validate_release(logical, topology, source_manifest)
    _, after = inspect_sources(root / "data/raw", source_manifest)
    ensure_equal(after, before, f"Raw inventory after run {run_number}")
    architecture_after = architecture_hash(root, source_manifest)
    return {
        "logical_tables": logical, "topology_validation": topology, "files": files,
        "raw_before": before, "raw_after": after,
        "architecture_sha256_before": architecture_before, "architecture_sha256_after": architecture_after,
        "wall_seconds": round(perf_counter() - started, 3),
        "process_peak_rss_bytes": process_peak_rss(),
    }


def remove_stage(stage, parent):
    if not stage.exists():
        return
    if stage.resolve() != stage or stage.parent != parent or not stage.name.startswith(".rstgcn_v1-stage-"):
        raise ValueError(f"Unexpected staging directory {stage}")
    children = list(stage.iterdir())
    if any(path.name not in OUTPUT_FILENAMES or not path.is_file() or path.is_symlink() for path in children):
        raise ValueError(f"Unexpected staging contents in {stage}")
    for path in children:
        path.unlink()
    stage.rmdir()


def publish_stage(stage, destination, manifest):
    if destination.exists():
        if destination.is_symlink() or not destination.is_dir():
            raise ValueError(f"Unexpected existing output path {destination}")
        if {path.name for path in destination.iterdir()} != OUTPUT_FILENAMES:
            raise ValueError(f"Unexpected existing output inventory in {destination}")
        existing = json.loads((destination / MANIFEST).read_text(encoding="utf-8"))
        expected_logical = {name: info["logical_sha256"] for name, info in manifest["logical_tables"].items()}
        actual_logical = {name: info["logical_sha256"] for name, info in existing["logical_tables"].items()}
        ensure_equal(actual_logical, expected_logical, "Existing production logical fingerprints")
        for filename, info in existing["files"].items():
            ensure_equal(sha256_file(destination / filename), info["file_sha256"], f"Existing {filename} integrity")
        return "verified_existing"
    write_json(stage / MANIFEST, manifest)
    stage.rename(destination)
    return "published"


def preprocess(root):
    source_manifest, config = read_config(root)
    parent = (root / "data/interim").resolve(strict=True)
    if not parent.is_relative_to(root):
        raise ValueError("Production staging directory resolves outside the project")
    destination = parent / config["dataset_version"]
    stages, runs = [], []
    try:
        for run_number in (1, 2):
            stage = Path(tempfile.mkdtemp(prefix=".rstgcn_v1-stage-", dir=parent))
            stages.append(stage)
            runs.append(build_stage(stage, root, source_manifest, config, run_number))
        first, second = runs
        for key in ("logical_tables", "topology_validation", "raw_before", "raw_after",
                    "architecture_sha256_before", "architecture_sha256_after"):
            if first[key] != second[key]:
                raise ValueError(f"Deterministic run verification differs in {key}")
        manifest = {
            "dataset_version": config["dataset_version"],
            "release_id": source_manifest["release_id"],
            "source_manifest": "configs/source_manifest.json",
            "source_manifest_sha256": sha256_file(root / "configs/source_manifest.json"),
            "source_commit": source_manifest["commit"],
            "archive_provenance": source_manifest["archive"],
            "licensing": source_manifest["licensing"],
            "config": config,
            "logical_fingerprint": {
                "digest": "SHA-256",
                "encoding": "serialized Arrow schema followed by each ordered deserialized Arrow IPC record batch",
                "logical_batch_rows": FINGERPRINT_BATCH_ROWS,
            },
            "deterministic_rerun": {
                "passed": True,
                "compared": ["record counts", "schemas and column roles", "original label values", "route alignment",
                             "candidate times and gaps", "quality-mask distributions", "topology rows"],
            },
            "environment": {"python": platform.python_version(), "pyarrow": pa.__version__,
                            "pyyaml": yaml.__version__, "system": platform.system()},
            "runs": [{key: value for key, value in run.items() if key not in ("logical_tables", "topology_validation")}
                     for run in runs],
            "logical_tables": first["logical_tables"],
            "topology_validation": first["topology_validation"],
            "files": first["files"],
        }
        status = publish_stage(stages[0], destination, manifest)
        if status == "verified_existing":
            published = json.loads((destination / MANIFEST).read_text(encoding="utf-8"))
            manifest["files"] = published["files"]
        LOG.info("Verified both independent materializations. Production status: %s", status)
        return manifest, status
    finally:
        for stage in stages:
            remove_stage(stage, parent)
