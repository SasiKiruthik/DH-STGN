"""Resolve the exact issued occurrences and build ordered forecast embeddings."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..data.batching import GraphBatch
from ..data.forecast_inputs import IssuedForecasts
from ..data.input_validation import require
from ..data.tensor_adapter import GraphInput
from .hierarchical_fusion import BOTTOM_UP
from .input_representation import NodeFeatures


SCHEDULED = BOTTOM_UP[1]


@dataclass(frozen=True)
class QueryRepresentations:
    train: Tensor
    station: Tensor
    scheduled_edge_rows: Tensor


def scheduled_edge_rows(graph, train):
    """Join on both endpoints, occurrence ID and station step without collapsing parallels."""
    block = graph[SCHEDULED]
    query_src, query_dst = train["run_local_index"], train["station_local_index"]
    if not len(train):
        return query_src.new_empty(0)
    source, destination = block.edge_index
    edges = torch.stack((source, destination, block.scheduled_visit_id, block.category_station_step), dim=1)
    queries = torch.stack((query_src, query_dst, train["target_schedule_row"], train["station_step"]), dim=1)
    keys, inverse = torch.unique(torch.cat((edges, queries)), dim=0, return_inverse=True)
    source_groups, query_groups = inverse.split((len(edges), len(queries)))
    counts = torch.bincount(source_groups, minlength=len(keys))
    require(bool((counts[query_groups] == 1).all()), "Missing or ambiguous scheduled edge occurrence")
    require(query_groups.unique().numel() == len(queries), "Duplicate issued train occurrence")
    positions = query_src.new_full((len(keys),), -1)
    positions[source_groups] = torch.arange(len(edges), device=query_src.device)
    return positions[query_groups]


class QueryRepresentation(nn.Module):
    def __init__(self, design):
        super().__init__()
        settings = design["queries"]
        hidden, output = settings["hidden_dims"]
        require(settings["train_stop_steps"] == settings["station_horizons_hours"] == [1, 2, 3]
                and settings["train_scheduled_edge_width"] == 12 and design["activation"] == "GELU",
                "Query settings differ from the accepted forecast design")
        self.hidden = design["hidden_dim"]
        self.step = nn.Embedding(3, settings["horizon_embedding_dim"])
        self.horizon = nn.Embedding(3, settings["horizon_embedding_dim"])
        self.train_mlp = nn.Sequential(nn.Linear(settings["train_input_dim"], hidden), nn.GELU(),
                                      nn.Dropout(design["dropout"]), nn.Linear(hidden, output))
        self.station_mlp = nn.Sequential(nn.Linear(settings["station_input_dim"], hidden), nn.GELU(),
                                        nn.Dropout(design["dropout"]), nn.Linear(hidden, output))

    def forward(self, enriched: NodeFeatures, inputs: GraphInput | GraphBatch, issued: IssuedForecasts):
        batched = isinstance(inputs, GraphBatch)
        identities = inputs.identities if batched else (inputs.identity,)
        require(issued.identities == identities, "Forecast query identity differs from current graph")
        graph = inputs.graph
        train, station = issued.train, issued.station
        device = enriched["train_node"].device
        for kind, values in enriched.items():
            require(values.shape == (graph[kind].num_nodes, self.hidden)
                    and values.device == device and values.dtype == self.step.weight.dtype,
                    f"{kind}: enriched node rows do not match query inputs")
        references = ((train, "train_node", "run_local_index", "run_index"),
                      (train, "station_node", "station_local_index", "target_station_index"),
                      (station, "station_node", "station_local_index", "station_index"))
        for rows, kind, local, key in references:
            indices, sample = rows[local], rows["sample_index"]
            block = graph[kind]
            require(indices.dtype == sample.dtype == torch.int64 and indices.device == sample.device == device
                    and bool(((indices >= 0) & (indices < block.num_nodes)).all()),
                    f"{kind}: forecast query local indices differ")
            require(torch.equal(block.global_index[indices], rows[key])
                    and bool(block.presence[indices].all())
                    and (torch.equal(block.batch[indices], sample) if batched else not bool(sample.any())),
                    f"{kind}: forecast query node identity, presence or batch differs")
        service = graph["train_node"].get("service_index")
        require(service is None or torch.equal(service[train["run_local_index"]], train["service_index"]),
                "Forecast query service differs")
        cutoff = torch.tensor([identity.cutoff_minute for identity in identities], device=device, dtype=torch.int64)
        hourly = torch.tensor([identity.family == "hourly_joint" for identity in identities], device=device)
        for rows, step in ((train, "station_step"), (station, "horizon_hours")):
            require(torch.equal(rows["cutoff_minute"], cutoff[rows["sample_index"]])
                    and rows[step].dtype == torch.int64 and bool(((rows[step] >= 1) & (rows[step] <= 3)).all()),
                    "Forecast query cutoff, station step or horizon differs")
        require(bool(hourly[station["sample_index"]].all())
                and torch.equal(station["target_hour"], station["cutoff_minute"] // 60 + station["horizon_hours"] - 1),
                "Station queries must belong to an hourly issue and consistent target interval")
        edge_rows = scheduled_edge_rows(graph, train)
        raw = graph[SCHEDULED].edge_attr
        require(raw.shape == (graph[SCHEDULED].num_edges, 12), "Expected 12 frozen scheduled edge features")
        train_latent = self.train_mlp(torch.cat((
            enriched["train_node"][train["run_local_index"]], enriched["station_node"][train["station_local_index"]],
            self.step(train["station_step"] - 1), raw[edge_rows],
        ), dim=-1))
        station_latent = self.station_mlp(torch.cat((
            enriched["station_node"][station["station_local_index"]], self.horizon(station["horizon_hours"] - 1),
        ), dim=-1))
        return QueryRepresentations(train_latent, station_latent, edge_rows)
