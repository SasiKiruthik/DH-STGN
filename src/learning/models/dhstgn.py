"""Integrated forecast model using issued queries and cutoff-known inputs."""

from dataclasses import dataclass, replace

from torch import nn

from ..data.batching import GraphBatch
from ..data.forecast_inputs import IssuedForecasts
from ..data.tensor_adapter import GraphInput
from .hierarchical_fusion import HierarchicalEncoder
from .prediction_heads import HeadPredictions, PredictionHeads
from .query_representation import SCHEDULED, QueryRepresentation
from .temporal_history import PreparedHistory


@dataclass(frozen=True)
class ForecastPredictions:
    issued: IssuedForecasts
    heads: HeadPredictions

    def summarize(self):
        return self.heads.summarize()


class DHSTGN(nn.Module):
    def __init__(self, contract, design):
        super().__init__()
        self.encoder = HierarchicalEncoder(contract, design)
        self.queries = QueryRepresentation(design)
        self.heads = PredictionHeads(design)
        columns = contract.edges[SCHEDULED].columns
        self.scheduled_valid_column = columns.index("scheduled_time_valid")
        self.dwell_missing_column = columns.index("scheduled_dwell_minutes__missing")

    def predict_queries(self, inputs, issued, representations):
        raw = inputs.graph[SCHEDULED].edge_attr[representations.scheduled_edge_rows]
        scheduled_valid = raw[:, self.scheduled_valid_column].bool()
        dwell_known = ~raw[:, self.dwell_missing_column].bool()
        timing = replace(issued.timing, arrival_anchor=issued.timing.arrival_anchor & scheduled_valid,
                         departure_anchor=issued.timing.departure_anchor & scheduled_valid & dwell_known)
        return self.heads(representations.train, representations.station, timing)

    def forward(self, inputs: GraphInput | GraphBatch, history: PreparedHistory | tuple[PreparedHistory, ...],
                issued: IssuedForecasts, *, bottom_up: bool = True, top_down: bool = True):
        enriched = self.encoder(inputs, history, bottom_up=bottom_up, top_down=top_down)
        representations = self.queries(enriched, inputs, issued)
        return ForecastPredictions(issued, self.predict_queries(inputs, issued, representations))
