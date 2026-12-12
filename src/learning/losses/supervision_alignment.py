"""Verify retrospective labels and cohort lineage against issued forecasts."""

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import torch
from torch import Tensor

from ..data.input_validation import require


@dataclass(frozen=True)
class Observations:
    prediction_rows: Tensor
    targets: Tensor
    sample_indices: Tensor
    source_keys: np.ndarray


@dataclass(frozen=True)
class Cohorts:
    station_rows: Tensor
    train_rows: Tensor
    group_indices: Tensor
    counts: Tensor
    horizons: Tensor
    sample_indices: Tensor
    source_keys: np.ndarray


def _array(rows, name):
    return rows[name].detach().cpu().numpy()


def _integers(rows, name):
    values = _array(rows, name)
    require(values.shape == (len(rows),) and np.issubdtype(values.dtype, np.integer),
            f"Invalid index column {name}")
    return values


def _mask(rows, name):
    values = _array(rows, name)
    require(values.shape == (len(rows),) and values.dtype == np.bool_, f"Invalid mask {name}")
    return values


def _indices(rows, name, upper):
    values = _integers(rows, name)
    require(((values >= 0) & (values < upper)).all(), f"Out-of-range {name}")
    return values


def _samples(rows, issued):
    if len(issued.identities) == 1 and "sample_index" not in rows.tensors:
        return np.zeros(len(rows), dtype=np.int64)
    return _indices(rows, "sample_index", len(issued.identities))


def _tensor(array, device):
    return torch.as_tensor(array, dtype=torch.int64, device=device)


def _take(rows, name, indices, device):
    values = rows[name]
    return values[_tensor(indices, values.device)].to(device)


def _empty(device):
    return torch.empty(0, dtype=torch.int64, device=device)


def _train(issued, train, device):
    samples = _samples(train, issued)
    indices = (_indices(train, "query_index", len(issued.train)) if "query_index" in train.tensors
               else np.arange(len(issued.train), dtype=np.int64))
    target_ids = _integers(train, "sample_id")
    require(len(indices) == len(train) and len(np.unique(indices)) == len(indices)
            and np.array_equal(target_ids, _integers(issued.train, "sample_id")[indices])
            and np.array_equal(samples, _samples(issued.train, issued)[indices]),
            "Train supervision differs from issued query identity or graph ownership")
    for sample, identity in enumerate(issued.identities):
        pred_rows = indices[samples == sample]
        require((_integers(issued.train, "cutoff_minute")[pred_rows] == identity.cutoff_minute).all()
                and all(issued.train.metadata["split"][i] == identity.split
                        and issued.train.metadata["family"][i] == identity.family
                        and issued.train.metadata["prediction_cutoff"][i] == identity.cutoff for i in pred_rows),
                "Train queries cross a cutoff, family or split")
    require(not _mask(train, "independent_departure_provenance").any(), "Independent departure provenance is unavailable")
    arrival_mask, severe_mask = _mask(train, "arrival_mask"), _mask(train, "severe_mask")
    common = arrival_mask & severe_mask
    require(np.array_equal(_array(train, "severe_delay")[common], _array(train, "arrival_delay_minutes")[common] >= 60),
            "Severe supervision differs from the reported 60-minute threshold")

    def take(mask, name):
        rows = np.flatnonzero(mask)
        rows = rows[np.argsort(indices[rows], kind="stable")]
        visits = [train.metadata["source_row_number"][i] for i in rows]
        require(all(isinstance(v, int) and v >= 0 and train.metadata["source_row_id"][i] is not None
                    for v, i in zip(visits, rows, strict=True)), "Eligible train target has no exact source visit")
        return Observations(_tensor(indices[rows], device), _take(train, name, rows, device),
                            _tensor(samples[rows], device), np.asarray(visits, dtype=np.int64)[:, None])

    return (take(arrival_mask, "arrival_delay_minutes"), take(severe_mask, "severe_delay"), indices, samples)


def _station_keys(rows, samples):
    return list(zip(samples, _integers(rows, "station_index"), _integers(rows, "horizon_hours"),
                    _integers(rows, "target_hour"), strict=True))


def _station(issued, station, device, view):
    if station is None:
        require(not len(issued.station), "Issued station targets are missing")
        return Observations(_empty(device), _empty(device), _empty(device), np.empty((0, 2), dtype=np.int64)), None
    metadata = ("station_code", "split", "prediction_cutoff", "target_interval_start", "target_interval_end")
    issued_rows = issued.station
    keys = _station_keys(issued_rows, _samples(issued_rows, issued))
    reference = {key: i for i, key in enumerate(keys)}
    require(len(keys) == len(reference), "Duplicate issued station forecast")
    samples = _samples(station, issued)
    target_keys = _station_keys(station, samples)
    views = station.metadata["view"]
    require(set(views) <= {"actual", "scheduled"} and len(set(zip(views, target_keys, strict=True))) == len(station)
            and all(key in reference for key in target_keys), "Invalid, duplicate, or unissued station target")
    mapping = np.asarray([reference[key] for key in target_keys], dtype=np.int64)
    require(np.array_equal(_integers(station, "station_local_index"),
                           _integers(issued_rows, "station_local_index")[mapping])
            and all(value == issued_rows.metadata[name][i]
                    for name in metadata for value, i in zip(station.metadata[name], mapping, strict=True)),
            "Station target interval or graph identity differs from issuance")
    eligible = _mask(station, "target_available")
    require(not (eligible & (_integers(station, "eligible_observation_count") <= 0)).any(),
            "Valid station target must have positive observation count")
    chosen = np.flatnonzero(np.asarray(views, dtype=object) == view)
    require(len(chosen) == len(issued_rows), f"Missing issued station targets for {view} view")
    chosen = chosen[eligible[chosen]]
    chosen = chosen[np.argsort(mapping[chosen], kind="stable")]
    source_keys = np.column_stack((_integers(station, "station_index")[chosen], _integers(station, "target_hour")[chosen]))
    return Observations(_tensor(mapping[chosen], device), _take(station, "target_mean_minutes", chosen, device),
                        _tensor(samples[chosen], device), source_keys), mapping


def _cohort_groups(issued, station, groups):
    samples = _samples(groups, issued)
    station_ref = _indices(groups, "station_target_index", len(station))
    require(np.array_equal(samples, _samples(station, issued)[station_ref])
            and len(np.unique(station_ref)) == len(station_ref), "Duplicate or cross-graph hierarchy station target")
    require(np.isin(np.flatnonzero(_mask(station, "target_available")), station_ref).all(),
            "Available station target has no frozen hierarchy coverage row")
    full = _integers(groups, "full_station_target_member_count")
    matched = _integers(groups, "matched_unique_visit_count")
    require(np.array_equal(full, _integers(station, "eligible_observation_count")[station_ref])
            and ((full >= 0) & (matched >= 0) & (matched <= full)).all()
            and np.array_equal(matched, _integers(groups, "matched_query_count"))
            and np.array_equal(_mask(groups, "full_cohort_alignment"), (full > 0) & (matched == full))
            and np.array_equal(_mask(groups, "partial_cohort_alignment"), (matched > 0) & (matched < full)),
            "Hierarchy cohort counts or masks are inconsistent")
    horizons = _integers(station, "horizon_hours")[station_ref]
    hours = _integers(station, "target_hour")[station_ref]
    views = np.asarray(station.metadata["view"], dtype=object)[station_ref]
    for key, sample, row, horizon, hour, view in zip(groups.metadata["key"], samples, station_ref,
                                                     horizons, hours, views, strict=True):
        identity = issued.identities[sample]
        start = identity.cutoff + timedelta(hours=int(horizon) - 1)
        require(identity.family == "hourly_joint" and identity.cutoff_minute % 60 == 0 and horizon in (1, 2, 3)
                and key == (view, identity.split, identity.cutoff_minute // 60, horizon, hour,
                            station.metadata["station_code"][row])
                and hour == identity.cutoff_minute // 60 + horizon - 1
                and station.metadata["split"][row] == identity.split
                and station.metadata["prediction_cutoff"][row] == identity.cutoff
                and station.metadata["target_interval_start"][row] == start
                and station.metadata["target_interval_end"][row] == start + timedelta(hours=1),
                "Hierarchy group differs from the exact station, cutoff, split or target interval")
    return samples, station_ref, full, matched, horizons, hours, views


def _cohort_members(issued, train, members, groups, train_rows, train_samples, samples, matched, hours, views):
    by_group = _indices(members, "group_index", len(groups))
    by_train = _indices(members, "train_target_index", len(train))
    visits = _integers(members, "source_row_number")
    require((visits >= 0).all() and np.array_equal(_samples(members, issued), samples[by_group])
            and np.array_equal(train_samples[by_train], samples[by_group])
            and np.array_equal(_integers(members, "sample_id"), _integers(train, "sample_id")[by_train])
            and np.array_equal(np.bincount(by_group, minlength=len(groups)), matched)
            and len(np.unique(np.column_stack((by_group, visits)), axis=0)) == len(visits),
            "Invalid, duplicate or cross-snapshot hierarchy member")
    available = _mask(train, "arrival_mask")[by_train]
    for group, row, visit, valid in zip(by_group, by_train, visits, available, strict=True):
        station = groups.metadata["key"][group][5]
        require(issued.train.metadata["target_station_code"][train_rows[row]] == station
                and train.metadata["source_row_number"][row] == visit,
                "Hierarchy member differs from the exact train visit")
        name = f"candidate_{views[group]}_hour"
        hour = train.metadata[name][row]
        require((hour is None and not valid) or hour == hours[group], "Hierarchy member targets a different interval")
    return by_group, by_train, available


@dataclass(frozen=True)
class AlignedSupervision:
    arrival: Observations
    severe: Observations
    station: Observations
    station_mapping: np.ndarray | None
    train_mapping: np.ndarray
    train_samples: np.ndarray


def align_observations(issued, labels, device, view):
    require(view in ("actual", "scheduled"), "Unknown station objective view")
    arrival, severe, train_mapping, train_samples = _train(issued, labels.train, device)
    station, station_mapping = _station(issued, labels.station, device, view)
    return AlignedSupervision(arrival, severe, station, station_mapping, train_mapping, train_samples)


def gather_cohorts(issued, labels, aligned, device, view):
    groups, members, station = labels.groups, labels.members, labels.station
    if groups is None and members is None:
        require(not len(aligned.station.prediction_rows), "Available station targets require frozen hierarchy sidecars")
        return Cohorts(*(_empty(device) for _ in range(6)), np.empty((0, 2), dtype=np.int64))
    require(groups is not None and members is not None and station is not None, "Incomplete hierarchy sidecars")
    samples, station_ref, full, matched, horizons, hours, views = _cohort_groups(issued, station, groups)
    by_group, by_train, valid = _cohort_members(issued, labels.train, members, groups, aligned.train_mapping,
                                               aligned.train_samples, samples, matched, hours, views)
    invalid = np.bincount(by_group[~valid], minlength=len(groups))
    keep = ((views == view) & _mask(station, "target_available")[station_ref] & (full > 0)
            & (full == matched) & (invalid == 0))
    retained = keep[by_group]
    compact = np.cumsum(keep) - 1
    keys = np.column_stack((_integers(station, "station_index")[station_ref[keep]], hours[keep]))
    return Cohorts(_tensor(aligned.station_mapping[station_ref[keep]], device),
                   _tensor(aligned.train_mapping[by_train[retained]], device), _tensor(compact[by_group[retained]], device),
                   _tensor(full[keep], device), _tensor(horizons[keep], device), _tensor(samples[keep], device), keys)
