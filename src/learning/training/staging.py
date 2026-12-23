"""CPU objective alignment for an immutable, already planned four-graph update."""
from dataclasses import dataclass, fields, is_dataclass, replace

import torch

from .inputs import combine, H, E
from ..data.batching import GraphBatch
from ..losses.normalization import SampledCutoffs
from ..losses.supervision_alignment import align_observations, gather_cohorts


def tensors(value, transform):
    if isinstance(value,torch.Tensor):
        if value.requires_grad:
            raise ValueError("Cannot stage learned tensors")
        return transform(value)
    if isinstance(value,dict):
        return {k:tensors(v,transform) for k,v in value.items()}
    if isinstance(value,tuple):
        return tuple(tensors(v,transform) for v in value)
    if is_dataclass(value):
        return replace(value,**{f.name:tensors(getattr(value,f.name),transform)
                                for f in fields(value) if f.name not in ("identity","global_ids")})
    return value


@dataclass(frozen=True)
class Prepared:
    graph: object
    history: object
    issued: object
    objective: tuple

    def compute(self, trainer, counts):
        device = trainer.device
        def transfer(t):
            return t.to(device,non_blocking=True)
        g = self.graph.to(device)
        h = tensors(self.history,transfer)
        i = self.issued.to(device)
        aligned,cohorts,weights = tensors(self.objective,transfer)
        pred = trainer.model(g,h,i)
        heads = pred.heads
        if not (heads.arrival.mu.shape == heads.severe.logit.shape == heads.severe.arrival_probability.shape
                == (len(i.train),) and heads.station.mu.shape == (len(i.station),)):
            raise ValueError("Forecast dimension mismatch")
        loss = trainer.loss
        rows = loss.observation_losses(heads,aligned)
        terms = loss.hierarchy_terms(*loss.hierarchy_moments(heads,cohorts))
        obj = loss.reduce(heads,rows,weights,terms,trainer.epoch,counts)
        return trainer.checked(pred,obj)


def stage(samples, loss, batch_size, pin=False):
    identities = tuple(x[0].identity for x in samples)
    if batch_size not in (1,2) or sorted(i.family for i in identities) != sorted([H,E]*2):
        raise ValueError("Invalid update composition")
    counts = SampledCutoffs(2,2)
    counts.validate(loss.inventory,identities)
    if any(i.split != "train" for i in identities):
        raise ValueError("Only training inputs may enter updates")
    prepared = []
    for j in range(0,4,batch_size):
        graph,history,issued,labels = combine(samples[j:j+batch_size])
        if isinstance(graph,GraphBatch):
            graph = replace(graph,supervision=None,queries=None)
        view = loss.settings.station_view
        aligned = align_observations(issued,labels,"cpu",view)
        cohorts = gather_cohorts(issued,labels,aligned,"cpu",view)
        weights = loss.weights(issued,aligned,cohorts)
        if pin:
            history = tensors(history,lambda t:t.pin_memory())
        prepared.append(Prepared(graph,history,issued,(aligned,cohorts,weights)))
    return prepared


def backward(trainer,prepared):
    trainer.model.train()
    trainer.opt.zero_grad(set_to_none=True)
    total = 0.
    for micro in prepared:
        obj = micro.compute(trainer,SampledCutoffs(2,2))
        obj.total.backward()
        total = total + obj.total.detach()
        del obj
    return float(total)
