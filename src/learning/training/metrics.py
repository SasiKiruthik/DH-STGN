"""Selection on latent means with family-local visit aggregation."""
from collections import defaultdict

import numpy as np
import torch

from .inputs import H, E, index
from ..losses.supervision_alignment import align_observations


class Metrics:
    def __init__(self):
        self.visits = {f:defaultdict(lambda:[0.,0]) for f in (H,E)}
        self.station = {h:[0.,0] for h in (1,2,3)}

    def record(self, family, visits, arrival, horizons, station):
        for visit, error in zip(visits,arrival,strict=True):
            entry = self.visits[family][int(visit)]
            entry[0] += float(error)
            entry[1] += 1
        for horizon, error in zip(horizons,station,strict=True):
            entry = self.station[int(horizon)]
            entry[0] += float(error)
            entry[1] += 1

    def result(self):
        if not all(self.visits.values()) or not all(n for _,n in self.station.values()):
            raise ValueError("Insufficient selection support")
        visit = {f:float(np.mean([s/n for s,n in rows.values()])) for f,rows in self.visits.items()}
        counts = {f:sum(n for _,n in rows.values()) for f,rows in self.visits.items()}
        issue = {f:sum(s for s,_ in rows.values())/counts[f] for f,rows in self.visits.items()}
        station = {h:s/n for h,(s,n) in self.station.items()}
        score = sum(visit.values())/4 + sum(station.values())/6
        if not np.isfinite(score):
            raise FloatingPointError("Nonfinite validation")
        return dict(score=score,visit=visit,issue=issue,station=station,issues=counts,
                    visits={f:len(v) for f,v in self.visits.items()},
                    station_counts={h:n for h,(_,n) in self.station.items()})


@torch.no_grad()
def evaluate(trainer, samples):
    trainer.model.eval()
    metrics = Metrics()
    for g,h,i,labels in samples:
        heads = trainer.model(g.to(trainer.device),h.to(trainer.device),i.to(trainer.device)).heads
        aligned = align_observations(i,labels,"cpu","actual")
        def errors(dist, obs):
            return (dist.latent_moments().mean.cpu()[obs.prediction_rows] - obs.targets.double()).abs().tolist()
        metrics.record(g.identity.family, aligned.arrival.source_keys[:,0],
                       errors(heads.arrival,aligned.arrival),
                       i.station["horizon_hours"][aligned.station.prediction_rows].tolist(),
                       errors(heads.station,aligned.station))
    return metrics.result()


def validate(trainer, limits=None):
    keys = []
    for f in (H,E):
        times = index(f,"validation")["cutoff_minute"].to_list()
        if limits:
            times = [times[j] for j in np.linspace(0,len(times)-1,limits[f],dtype=int)]
        keys.extend((t,f) for t in times)
    result = evaluate(trainer,(trainer.source.get(k,{},"validation") for k in keys))
    result["graphs"] = len(keys)
    result["partial"] = limits is not None
    return result
