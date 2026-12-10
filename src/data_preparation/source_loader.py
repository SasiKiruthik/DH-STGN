"""Resolve verified sources by their content and stream logical CSV records."""

import csv
import hashlib
import json
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Repeated JSON key {key!r}")
        result[key] = value
    return result


@dataclass(frozen=True)
class Source:
    role: str
    path: Path
    spec: dict

    def station_zones(self):
        with self.path.open(encoding=self.spec["encoding"]) as stream:
            zones = json.load(stream, object_pairs_hook=unique_json_object)
        if not isinstance(zones, dict) or any(not isinstance(zone, str) for zone in zones.values()):
            raise ValueError(f"Unexpected station-zone schema in {self.path}")
        return zones

    def records(self):
        if self.spec["format"] != "csv":
            raise ValueError(f"{self.role} has no CSV records")
        with self.path.open(encoding=self.spec["encoding"], newline="") as stream:
            reader = csv.reader(stream, strict=True)
            if next(reader, None) != self.spec["columns"]:
                raise ValueError(f"Unexpected {self.role} CSV header in {self.path}")
            ordinal = 0
            try:
                for ordinal, row in enumerate(reader, start=1):
                    yield ordinal, tuple(row)
            except csv.Error as error:
                raise ValueError(f"Unrecoverable CSV syntax after record {ordinal} in {self.path}") from error


def inspect_sources(raw_dir, manifest):
    specs = manifest["files"]
    role_by_hash = {spec["sha256"]: role for role, spec in specs.items()}
    if len(role_by_hash) != len(specs):
        raise ValueError("Manifest assigns the same file content more than once")
    sources, inventory = {}, {}
    for path in sorted(raw_dir.iterdir()):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Unexpected raw-directory entry {path}")
        digest = sha256_file(path)
        role = role_by_hash.get(digest)
        if role is None or role in sources:
            raise ValueError(f"Unrecognized or repeated raw content: {path.name} ({digest})")
        spec = specs[role]
        size = path.stat().st_size
        if size != spec["bytes"]:
            raise ValueError(f"Raw byte count differs for {path.name}")
        source = Source(role, path, spec)
        if spec["format"] == "csv":
            with path.open(encoding=spec["encoding"], newline="") as stream:
                if next(csv.reader(stream, strict=True), None) != spec["columns"]:
                    raise ValueError(f"CSV schema differs for {path.name}")
        elif spec["format"] == "json_object_of_strings":
            source.station_zones()
        elif spec["format"] == "markdown":
            with path.open(encoding=spec["encoding"]) as stream:
                if stream.readline().rstrip("\r\n") != spec["first_line"]:
                    raise ValueError(f"README signature differs for {path.name}")
        else:
            raise ValueError(f"Unknown manifest format {spec['format']!r}")
        sources[role] = source
        inventory[role] = {"local_filename": path.name, "bytes": size, "sha256": digest,
                           "canonical_role": role, "official_filename": spec["official_filename"]}
    if set(sources) != set(specs):
        raise ValueError(f"Missing source roles: {sorted(specs.keys() - sources.keys())}")
    return sources, inventory


def pad_fields(values, width):
    return (values + (None,) * width)[:width]


def observation_groups(source):
    """Bounded grouping preserves all rows and verifies the pinned file order."""
    seen = set()
    for key, rows in groupby(source.records(), key=lambda item: pad_fields(item[1], 2)):
        if key in seen:
            raise ValueError(f"Noncontiguous observation group {key!r}; group-local duplicate checks would be incomplete")
        seen.add(key)
        yield key, list(rows)
