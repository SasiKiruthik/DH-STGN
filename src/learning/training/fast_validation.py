"""Chronological validation. Supervision remains on the host, separate from the model."""
from collections import defaultdict
from time import perf_counter

import numpy as np
import torch

from .inputs import H, E, index
from .metrics import Metrics
from .store import prefetch
from ..data.batching import GraphSample, batch_samples
from ..data.forecast_inputs import batch_issued_forecasts
from ..losses.supervision_alignment import align_observations


def validation_keys():
    keys = sorted(((t,f) for f in (H,E) for t in index(f,"validation")["cutoff_minute"]),
                  key=lambda x:(x[0],x[1]==E))
    if len(set(keys)) != 3294 or sum(f == H for _,f in keys) != 54:
        raise ValueError("Incomplete validation index")
    return keys


def prepare(source, keys, stats):
    samples = [source.get(k,stats,"validation") for k in keys]
    graphs, histories, issues, labels = zip(*samples)
    aligned = [align_observations(i,y,"cpu","actual") for i,y in zip(issues,labels)]
    if len(keys) == 1:
        return graphs[0],histories[0],issues[0],issues,aligned
    batch = batch_samples([GraphSample(g,i.train_queries) for g,i in zip(graphs,issues)])
    return batch,histories,batch_issued_forecasts(batch,issues),issues,aligned


@torch.no_grad()
def predict(trainer, prepared):
    g,h,i,issues,aligned = prepared
    d = trainer.device
    history = tuple(v.to(d) for v in h) if isinstance(h,tuple) else h.to(d)
    heads = trainer.model(g.to(d),history,i.to(d)).heads
    train = heads.arrival.latent_moments().mean.cpu().split([len(x.train) for x in issues])
    station = heads.station.latent_moments().mean.cpu().split([len(x.station) for x in issues])
    for x,a,t,s in zip(issues,aligned,train,station,strict=True):
        if not t.isfinite().all() or not s.isfinite().all():
            raise FloatingPointError("Nonfinite validation prediction")
        yield (x.identities[0].family,a.arrival.source_keys[:,0],
               (t[a.arrival.prediction_rows]-a.arrival.targets.double()).abs().tolist(),
               x.station["horizon_hours"][a.station.prediction_rows].tolist(),
               (s[a.station.prediction_rows]-a.station.targets.double()).abs().tolist())


def full_validation(trainer, log=None, batch_size=2, audit=False):
    if batch_size not in (1,2):
        raise ValueError("Invalid batch size")
    trainer.model.eval()
    keys = validation_keys()
    stats = {}
    metrics = Metrics()
    # Independent row ledger for checking aggregation without a second model pass.
    ledger = defaultdict(list)
    groups = [keys[j:j+batch_size] for j in range(0,len(keys),batch_size)]
    start = perf_counter()
    done = 0
    def load(group):
        return prepare(trainer.source,group,stats)
    for prepared in prefetch(groups,load):
        for f,v,a,h,s in predict(trainer,prepared):
            metrics.record(f,v,a,h,s)
            if audit:
                ledger[f].extend(zip(v,a))
                ledger["station"].extend(zip(h,s))
            done += 1
        if log and done % 100 == 0:
            log(dict(graphs=done,elapsed=perf_counter()-start))
    if done != len(keys):
        raise ValueError("Lost validation graphs")
    result = metrics.result()
    if audit:
        means = []
        for f in (H,E,"station"):
            ids,errors = np.array(ledger[f]).T
            _,groups = np.unique(ids,return_inverse=True)
            values = np.bincount(groups,weights=errors)/np.bincount(groups)
            means.append(values.mean())
            if f == "station":
                np.testing.assert_allclose(values,list(result["station"].values()),rtol=1e-12)
            else:
                np.testing.assert_allclose(means[-1],result["visit"][f],rtol=1e-12)
        result["independent_score"] = float(np.dot(means,[.25,.25,.5]))
        np.testing.assert_allclose(result["score"],result["independent_score"],rtol=1e-12)
    return dict(**result,graphs=done,seconds=perf_counter()-start,preparation_ms=stats,partial=False)
