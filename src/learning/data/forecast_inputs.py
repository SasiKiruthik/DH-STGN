"""Issue cutoff-known forecast rows independently of retrospective outcomes."""

from dataclasses import dataclass, replace
from datetime import timedelta
import math

import polars as pl
import torch

from .batching import GraphBatch
from .input_validation import require
from .supervision_adapter import ForecastQueries, SupervisionAdapter, TensorRows
from .tensor_adapter import GraphInput, SnapshotIdentity
from ..models.unified_dwell import ScheduledTiming


@dataclass(frozen=True)
class IssuedForecasts:
    identities: tuple[SnapshotIdentity, ...]
    train: TensorRows
    station: TensorRows
    timing: ScheduledTiming

    @property
    def train_queries(self):
        require(len(self.identities) == 1, "Retrospective retrieval takes one issued snapshot")
        return ForecastQueries(self.identities[0], self.train)

    def to(self, device):
        return replace(self, train=self.train.to(device), station=self.station.to(device), timing=self.timing.to(device))


class ForecastIssuer:
    """Read the frozen query and schedule inputs, with no outcome tables."""

    def __init__(self, loader):
        self.train_adapter = SupervisionAdapter(loader)
        self.intervals = pl.scan_parquet(loader.directory / "supervision/station_forecast_index.parquet")
        self.routes = pl.scan_parquet(loader.directory / "static/train_route_templates.parquet").select(
            "schedule_row_number", "station_index", "service_index", "candidate_arrival_offset_minutes",
            "candidate_departure_offset_minutes", "route_position_valid", "is_destination",
        )

    def issue(self, inputs: GraphInput):
        train = self.train_adapter.issue(inputs).rows
        train = replace(train, tensors=train.tensors | {"sample_index": torch.zeros_like(train["sample_id"])})
        return IssuedForecasts((inputs.identity,), train, self._station(inputs), self._timing(train))

    def _station(self, inputs):
        identity = inputs.identity
        block = inputs.graph["station_node"]
        local = torch.where(block.presence.cpu())[0]
        keys = block.global_index.cpu()[local]
        rows = []
        if identity.family == "hourly_joint":
            rows = self.intervals.filter(
                pl.col("cutoff_hour") == identity.cutoff_minute // 60,
            ).sort("horizon_hours").collect().to_dicts()
        count, horizons = len(keys), len(rows)
        require(len({row["horizon_hours"] for row in rows}) == horizons, "Duplicate issued station horizon")
        for row in rows:
            start = identity.cutoff + timedelta(hours=row["horizon_hours"] - 1)
            require(row["horizon_hours"] in (1, 2, 3) and row["split"] == identity.split
                    and row["prediction_cutoff"] == identity.cutoff
                    and row["target_interval_start"] == start
                    and row["target_interval_end"] == start + timedelta(hours=1),
                    "Station interval differs from the frozen issuance contract")
        return TensorRows(
            {"station_index": keys.repeat(horizons), "station_local_index": local.repeat(horizons),
             "horizon_hours": torch.tensor([r["horizon_hours"] for r in rows], dtype=torch.int64).repeat_interleave(count),
             "target_hour": torch.tensor([r["target_hour"] for r in rows], dtype=torch.int64).repeat_interleave(count),
             "cutoff_minute": torch.full((count * horizons,), identity.cutoff_minute, dtype=torch.int64),
             "sample_index": torch.zeros(count * horizons, dtype=torch.int64)},
            {"station_code": tuple(identity.identities["station_node"][i] for i in local.tolist()) * horizons,
             "prediction_cutoff": (identity.cutoff,) * (count * horizons),
             "family": (identity.family,) * (count * horizons),
             "split": (identity.split,) * (count * horizons),
             "target_interval_start": tuple(r["target_interval_start"] for r in rows for _ in keys),
             "target_interval_end": tuple(r["target_interval_end"] for r in rows for _ in keys)},
        )

    def _timing(self, train):
        ids = train["target_schedule_row"].tolist()
        routes = self.routes.filter(pl.col("schedule_row_number").is_in(sorted(set(ids)))).collect()
        lookup = {row["schedule_row_number"]: row for row in routes.iter_rows(named=True)}
        require(len(lookup) == routes.height, "Duplicate static scheduled occurrence")
        arrival, departure, dwell, arrive_ok, depart_ok, terminal, known = [], [], [], [], [], [], []
        times = train.metadata
        for i, visit in enumerate(ids):
            require(visit in lookup, "Issued train timing occurrence is missing")
            row = lookup[visit]
            require(row["station_index"] == int(train["target_station_index"][i])
                    and row["service_index"] == int(train["service_index"][i]),
                    "Scheduled timing occurrence does not match train and station")
            arrived = row["candidate_arrival_offset_minutes"]
            departed = row["candidate_departure_offset_minutes"]
            lead = times["scheduled_lead_minutes"][i]
            candidate = times["conditional_scheduled_target_time"][i]
            valid_arrival = bool(row["route_position_valid"] and arrived is not None and arrived >= 0
                                 and lead is not None and math.isfinite(lead) and candidate is not None
                                 and times["prediction_cutoff"][i] + timedelta(minutes=lead) == candidate)
            valid_departure = bool(valid_arrival and departed is not None and departed >= arrived)
            arrival.append(lead if valid_arrival else 0.)
            departure.append(lead + departed - arrived if valid_departure else 0.)
            raw_dwell = times["scheduled_dwell_minutes"][i]
            dwell.append(float("nan") if raw_dwell is None else raw_dwell)
            arrive_ok.append(valid_arrival)
            depart_ok.append(valid_departure)
            terminal.append(bool(row["is_destination"]))
            known.append(bool(row["route_position_valid"] and row["is_destination"] is not None))
        return ScheduledTiming(*(torch.tensor(values, dtype=torch.float32) for values in (arrival, departure, dwell)),
                               *(torch.tensor(values, dtype=torch.bool) for values in (arrive_ok, depart_ok, terminal, known)))


def batch_issued_forecasts(batch: GraphBatch, forecasts: tuple[IssuedForecasts, ...]):
    """Combine station rows and timing alongside Task 6's collated train queries."""
    require(all(len(f.identities) == 1 for f in forecasts)
            and tuple(f.identities[0] for f in forecasts) == batch.identities, "Issued forecasts differ from graph batch")
    require(batch.queries is not None
            and torch.equal(batch.queries["sample_id"], torch.cat([f.train["sample_id"] for f in forecasts])),
            "Batch train query order differs")
    stations = [f.station for f in forecasts]
    table = {key: torch.cat([rows[key] for rows in stations]) for key in stations[0].tensors}
    ptr = batch.graph["station_node"].ptr
    table["station_local_index"] = torch.cat([rows["station_local_index"] + ptr[i] for i, rows in enumerate(stations)])
    table["sample_index"] = torch.cat([torch.full_like(rows["sample_index"], i) for i, rows in enumerate(stations)])
    metadata = {key: tuple(value for rows in stations for value in rows.metadata[key]) for key in stations[0].metadata}
    return IssuedForecasts(batch.identities, batch.queries, TensorRows(table, metadata),
                           ScheduledTiming.cat([f.timing for f in forecasts]))
