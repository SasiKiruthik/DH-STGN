"""Forecast queries and retrospective targets, kept outside model-input graphs."""

from dataclasses import dataclass, fields, replace
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import torch

from src.graph_construction.hierarchical_alignment import KEY

from .device_utils import resolve_device
from .input_validation import owned, require


@dataclass(frozen=True)
class TensorRows:
    tensors: dict
    metadata: dict

    def __len__(self):
        return len(next(iter(self.tensors.values())))

    def __getitem__(self, name):
        return self.tensors[name]

    def to(self, device):
        device = resolve_device(device)
        return replace(self, tensors={key: value.to(device) for key, value in self.tensors.items()})


def masked_pairs(predictions, targets, mask):
    """Select available pairs before any loss arithmetic or reduction."""
    require(predictions.shape == targets.shape == mask.shape and mask.dtype == torch.bool,
            "Predictions, targets and boolean mask must have matching shapes")
    return predictions[mask], targets[mask]


def integers(frame, *names):
    return {name: owned(frame[name].to_numpy(), np.int64) for name in names}


def flags(frame, *names):
    return {name: owned(frame[name].fill_null(False).to_numpy(), np.bool_) for name in names}


def masked_values(frame, name, valid, dtype=np.float32):
    values = frame[name].to_numpy()
    keep = valid.numpy()
    require(np.isfinite(values[keep]).all(), f"Available target {name} is not finite")
    return owned(np.where(keep, values, 0), dtype)


def columns(frame, *names):
    return {name: tuple(frame[name]) for name in names}


def node_references(identity, kind, keys, names):
    lookup = identity.global_to_local[kind]
    indices = [lookup.get(key, -1) for key in keys]
    require(all(i >= 0 and identity.identities[kind][i] == name for i, name in zip(indices, names, strict=True)),
            f"{kind}: query or target does not match a local graph identity")
    return owned(indices, np.int64)


@dataclass(frozen=True)
class ForecastQueries:
    identity: object
    rows: TensorRows

    def to(self, device):
        return replace(self, rows=self.rows.to(device))


@dataclass(frozen=True)
class Supervision:
    train: TensorRows
    station: TensorRows | None = None
    groups: TensorRows | None = None
    members: TensorRows | None = None

    def to(self, device):
        device = resolve_device(device)
        tables = {field.name: getattr(self, field.name) for field in fields(self)}
        return Supervision(**{name: table.to(device) if table is not None else None for name, table in tables.items()})


class SupervisionAdapter:
    def __init__(self, loader):
        self.loader = loader

    def issue(self, graph_input):
        identity = graph_input.identity
        cutoff = identity.cutoff_minute
        frame = self.loader.get_train_forecast_queries(cutoff, identity.family)
        require(frame["sample_id"].n_unique() == frame.height
                and ((frame["cutoff_minute"] == cutoff) & (frame["split"] == identity.split)
                     & (frame["family"] == identity.family) & (frame["prediction_cutoff"] == identity.cutoff)
                     & frame["station_step"].is_in([1, 2, 3])).all(), "Forecast queries cross a cutoff, family or split")
        run = node_references(identity, "train_node", frame["run_index"], frame["candidate_run_id"])
        station = node_references(identity, "station_node", frame["target_station_index"], frame["target_station_code"])
        require(all(identity.train_services[i] == number for i, number in zip(run.tolist(), frame["train_number"])),
                "Query service does not match the candidate run")
        tensors = integers(frame, "sample_id", "run_index", "service_index", "target_schedule_row",
                           "target_station_index", "station_step", "cutoff_minute")
        service_index = graph_input.graph["train_node"].get("service_index")
        if service_index is not None:
            require(torch.equal(service_index[run.to(service_index.device)].cpu(), tensors["service_index"]),
                    "Query global service index differs")
        tensors.update(run_local_index=run, station_local_index=station)
        metadata = columns(frame, "family", "split", "prediction_cutoff", "candidate_run_id", "train_number",
                           "target_station_code", "conditional_scheduled_target_time", "scheduled_lead_minutes",
                           "scheduled_dwell_minutes")
        return ForecastQueries(identity, TensorRows(tensors, metadata))

    def retrieve(self, queries, *, horizons=(1, 2, 3), hierarchy=True):
        """Labels follow the supplied issued query order, including unavailable rows."""
        identity = queries.identity
        require(len(set(horizons)) == len(horizons) and set(horizons) <= {1, 2, 3}, "Invalid station horizons")
        ids = queries.rows["sample_id"].tolist()
        labels = self.loader.get_train_supervision(ids)
        by_id = {key: i for i, key in enumerate(labels["sample_id"])}
        require(len(ids) == len(set(ids)) == len(by_id) == labels.height and set(ids) == by_id.keys(),
                "Frozen train supervision does not cover exactly the issued queries")
        labels = labels[[by_id[key] for key in ids]]
        available = flags(labels, "target_available", "valid_reported_departure_label", "independent_departure_provenance")
        arrival = available["target_available"]
        departure = arrival & available["valid_reported_departure_label"]
        split_end = datetime.fromisoformat(self.loader.grid.bounds()[identity.split]["end_exclusive"])
        require(all(identity.cutoff < time < split_end for time in
                    labels.filter("target_available")["candidate_reported_actual_arrival"]),
                "Available train target crosses the prediction cutoff or split")
        require(not available["independent_departure_provenance"].any(), "Frozen release has no independent departure provenance")
        require(labels.filter(pl.col("target_available") & ~pl.col("severe_delay").is_in([0, 1])).is_empty(),
                "Severe-delay label is not binary")
        train = TensorRows(integers(labels, "sample_id") | available | {
            "arrival_delay_minutes": masked_values(labels, "arrival_delay_minutes", arrival),
            "departure_delay_minutes": masked_values(labels, "departure_delay_minutes", departure),
            "severe_delay": masked_values(labels, "severe_delay", arrival, np.bool_),
            "arrival_mask": arrival, "departure_mask": departure, "severe_mask": arrival,
        }, columns(labels, "source_row_number", "source_row_id", "supervision_outcome",
                   "candidate_actual_hour", "candidate_scheduled_hour"))
        if identity.family != "hourly_joint" or not horizons:
            return Supervision(train)
        station = self._stations(identity, horizons)
        if not hierarchy:
            return Supervision(train, station)
        groups, members = self._hierarchy(identity, queries.rows, train, station, horizons)
        return Supervision(train, station, groups, members)

    def _stations(self, identity, horizons):
        views = self.loader.get_station_supervision(identity.cutoff_minute, horizons)
        frame = pl.concat([views[name].with_columns(pl.lit(name).alias("view")) for name in ("actual", "scheduled")])
        require(((frame["split"] == identity.split) & (frame["prediction_cutoff"] == identity.cutoff)
                 & frame["horizon_hours"].is_in(horizons)).all(), "Station supervision crosses a cutoff or split")
        split_end = datetime.fromisoformat(self.loader.grid.bounds()[identity.split]["end_exclusive"])
        for row in frame.select("horizon_hours", "target_interval_start", "target_interval_end").unique().iter_rows():
            horizon, start, end = row
            require(start == identity.cutoff + timedelta(hours=horizon - 1) and end == start + timedelta(hours=1)
                    and end <= split_end,
                    "Station supervision interval differs")
        local = node_references(identity, "station_node", frame["station_index"], frame["station_code"])
        mask = flags(frame, "target_available")["target_available"]
        values = integers(frame, "station_index", "horizon_hours", "target_hour", "eligible_observation_count")
        values.update(station_local_index=local, target_available=mask,
                      target_mean_minutes=masked_values(frame, "target_mean_minutes", mask))
        return TensorRows(values, columns(frame, "view", "split", "station_code", "prediction_cutoff",
                                          "target_interval_start", "target_interval_end"))

    def _hierarchy(self, identity, queries, train, stations, horizons):
        tables = [self.loader.get_hierarchical_alignment(identity.cutoff_minute, h) for h in horizons]
        groups, members = (pl.concat([table[name] for table in tables]) for name in ("cohorts", "matches"))
        cutoff = identity.cutoff_minute // 60
        station_keys = zip(stations.metadata["view"], stations.metadata["split"], [cutoff] * len(stations),
                           stations["horizon_hours"].tolist(), stations["target_hour"].tolist(),
                           stations.metadata["station_code"], strict=True)
        station_rows = {key: i for i, key in enumerate(station_keys)}
        group_keys = groups.select(KEY).rows()
        group_rows = {key: i for i, key in enumerate(group_keys)}
        require(len(station_rows) == len(stations) and len(group_rows) == groups.height
                and group_rows.keys() <= station_rows.keys(), "Hierarchy group does not match a station target")
        station_index = owned([station_rows[key] for key in group_keys], np.int64)
        group_flags = flags(groups, "full_cohort_alignment", "partial_cohort_alignment")
        counts = integers(groups, "full_station_target_member_count", "matched_query_count", "matched_unique_visit_count")
        matched, full = counts["matched_unique_visit_count"], counts["full_station_target_member_count"]
        require(torch.equal(full, stations["eligible_observation_count"][station_index])
                and (full > 0).all() and ((matched >= 0) & (matched <= full)).all()
                and torch.equal(group_flags["full_cohort_alignment"], matched == full)
                and torch.equal(group_flags["partial_cohort_alignment"], (matched > 0) & (matched < full)),
                "Hierarchy cohort counts or alignment masks differ")
        coverage = owned(groups["coverage_ratio"].to_numpy(), np.float32)
        require(torch.allclose(coverage, matched / full), "Hierarchy coverage ratio differs")
        train_rows = {key: i for i, key in enumerate(queries["sample_id"].tolist())}
        member_groups, member_trains = [], []
        for key in members.select(*KEY, "sample_id", "source_row_number").iter_rows():
            group_row, train_row = group_rows.get(key[:-2]), train_rows.get(key[-2])
            require(group_row is not None and train_row is not None,
                    "Hierarchy membership requires the corresponding station target and full issued query set")
            require(train.metadata["source_row_number"][train_row] == key[-1]
                    and queries.metadata["target_station_code"][train_row] == key[5],
                    "Hierarchy member does not match the train visit")
            member_groups.append(group_row)
            member_trains.append(train_row)
        group_index = owned(member_groups, np.int64)
        require(torch.equal(torch.bincount(group_index, minlength=groups.height), counts["matched_query_count"]),
                "Hierarchy member references differ from the cohort count")
        return (
            TensorRows(counts | group_flags | {"coverage_ratio": coverage, "station_target_index": station_index},
                       {"key": tuple(group_keys)}),
            TensorRows(integers(members, "sample_id", "source_row_number")
                       | {"group_index": group_index, "train_target_index": owned(member_trains, np.int64)}, {}),
        )
