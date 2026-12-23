"""Update-boundary trainer. Callers control the run budget and validation cadence."""
import math
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from .inputs import ROOT, GRAPHS, H, E, DESIGN, TRAIN, RELEASE, combine, move, timed
from ..models.dhstgn import DHSTGN
from ..losses.training_weights import build_training_weights
from ..losses.multitask_loss import MultitaskLoss, ObjectiveSettings
from ..losses.normalization import SampledCutoffs
from ...validation.release import sha

STEPS = 193
LIMIT = STEPS * TRAIN["schedule"]["max_epochs"]


def plan(pools, seed, epoch):
    """Recompute the exact rotation from a one-based epoch and stable sorted pools."""
    hours, events = (sorted(pools[f]) for f in (H, E))
    if len(hours) != 386 or len(events) != 23160 or epoch < 1:
        raise ValueError("Unexpected sampling population or epoch")
    cycle, offset = divmod(epoch - 1, len(events) // len(hours))
    random.Random(f"{seed}:hour:{epoch}").shuffle(hours)
    random.Random(f"{seed}:event:{cycle}").shuffle(events)
    events = events[offset*386:(offset+1)*386]
    pairs = [(t, family) for h,e in zip(hours, events, strict=True) for t,family in ((h,H),(e,E))]
    return [pairs[i:i+4] for i in range(0, len(pairs), 4)]


def rate(step):
    if not 1 <= step <= LIMIT:
        raise ValueError("Update outside schedule")
    peak = TRAIN["optimizer"]["learning_rate"]
    minimum = TRAIN["schedule"]["min_learning_rate"]
    warm = STEPS * TRAIN["schedule"]["warmup_epochs"]
    if step <= warm:
        return peak * step / warm
    phase = (step-warm)/(LIMIT-warm)
    return minimum + (peak-minimum)*(1+math.cos(math.pi*phase))/2


def rng():
    alg, keys, pos, gaussian, cached = np.random.get_state()
    return (random.getstate(), (alg, keys.tolist(), pos, gaussian, cached),
            torch.get_rng_state(), torch.cuda.get_rng_state_all())


def restore_rng(state):
    py, numpy, cpu, cuda = state
    random.setstate(py)
    np.random.set_state(numpy)
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state_all(cuda)


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


class Trainer:
    def __init__(self, source, seed=42, device="cuda"):
        if seed not in TRAIN["seeds"]:
            raise ValueError("Unapproved seed")
        self.source, self.seed, self.device = source, seed, torch.device(device)
        torch.set_num_threads(4)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.model = DHSTGN(source.adapter.contract, DESIGN).to(device)
        if sum(p.numel() for p in self.model.parameters() if p.requires_grad) != 2171943:
            raise ValueError("Parameter count changed")
        self.inventory = build_training_weights(ROOT, GRAPHS)
        self.loss = MultitaskLoss(self.inventory, ObjectiveSettings.from_config(DESIGN, TRAIN))
        cfg = TRAIN["optimizer"]
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=rate(1), betas=tuple(cfg["betas"]),
                                     eps=cfg["epsilon"], weight_decay=cfg["weight_decay"])
        self.step = self.stale = self.validated = 0
        self.best = math.inf
        self.signature = (1, seed, str(self.device), RELEASE, self.inventory.fingerprint,
                          source.adapter.contract.source_sha256,
                          *(sha(ROOT / f"configs/{name}.yaml") for name in ("training_initial","model_design")))

    @property
    def epoch(self):
        return self.step // STEPS + 1

    def schedule(self):
        return plan(self.inventory.cutoffs, self.seed, self.epoch)

    def state(self):
        return dict(signature=self.signature, step=self.step, epoch=self.epoch,
                    sampler=(self.seed, self.epoch, self.step % STEPS, ((self.epoch-1) % 60)*386),
                    scheduler=(self.step, rate(max(1,self.step))), best=self.best,
                    stale=self.stale, validated=self.validated, rng=rng(),
                    model=self.model.state_dict(), optimizer=self.opt.state_dict())

    def save(self, path):
        atomic_save(self.state(), path)

    def resume(self, path):
        d = torch.load(path, map_location="cpu", weights_only=True)
        n = d["step"]
        epoch = n // STEPS + 1
        if (d["signature"] != self.signature or not 0 <= n <= LIMIT or d["epoch"] != epoch
                or d["sampler"] != (self.seed,epoch,n % STEPS,((epoch-1) % 60)*386)
                or d["scheduler"] != (n,rate(max(1,n)))
                or d["optimizer"]["param_groups"][0]["lr"] != d["scheduler"][1]
                or len(d["rng"][3]) != torch.cuda.device_count()
                or not 0 <= d["stale"] <= d["validated"] <= n//STEPS):
            raise ValueError("Incompatible training checkpoint")
        self.model.load_state_dict(d["model"], strict=True)
        self.opt.load_state_dict(d["optimizer"])
        self.step, self.best, self.stale, self.validated = n,d["best"],d["stale"],d["validated"]
        restore_rng(d["rng"])

    def micro(self, samples, counts, stats):
        batch = combine(samples)
        g,h,i,y = timed(stats,"transfer",lambda: move(batch,self.device),self.device)
        pred = timed(stats,"forward",lambda: self.model(g,h,i),self.device)
        obj = timed(stats,"objective",lambda: self.loss(pred,y,epoch=self.epoch,sampled=counts),self.device)
        return self.checked(pred,obj)

    @staticmethod
    def checked(pred,obj):
        heads = pred.heads
        outputs = [*vars(heads.arrival).values(), *vars(heads.station).values(),
                   heads.severe.logit, heads.severe.arrival_probability, obj.total, *obj.normalized.values()]
        if (not torch.stack([x.isfinite().all() for x in outputs]).all()
                or heads.departure.distribution is not heads.arrival or heads.departure.additional_dwell.any()
                or obj.normalized["independent_departure"] != 0 or obj.total.dtype != torch.float64):
            raise FloatingPointError("Prediction, objective or dwell invariant failed")
        return obj

    def gradients(self, samples, stats, batch_size=1, reference=False):
        if batch_size not in (1,2):
            raise ValueError("Unsupported physical batch")
        counts = SampledCutoffs(*(sum(x[0].identity.family == f for x in samples) for f in (H,E)))
        self.opt.zero_grad(set_to_none=True)
        total = 0.
        for j in range(0,len(samples),batch_size):
            obj = self.micro(samples[j:j+batch_size],counts,stats)
            if reference:
                total = total + obj.total
            else:
                total += float(obj.total.detach())
                timed(stats,"backward",obj.total.backward,self.device)
            del obj
        if reference:
            total.backward()
            total = float(total.detach())
        return total

    def update(self, samples, stats, batch_size=1):
        if self.step >= LIMIT or self.stale >= TRAIN["schedule"]["early_stopping_patience_epochs"]:
            raise ValueError("Training budget exhausted")
        if sorted(x[0].identity.family for x in samples) != sorted([H,E]*2):
            raise ValueError("Unbalanced update")
        self.model.train()
        loss = self.gradients(samples,stats,batch_size)
        self.apply_update(loss,stats)

    def apply_update(self, loss, stats):
        def apply():
            params = list(self.model.parameters())
            norm = torch.nn.utils.clip_grad_norm_(params, TRAIN["optimizer"]["clip_global_norm"],
                                                  error_if_nonfinite=True)
            clipped = torch.linalg.vector_norm(torch.stack([v.grad.norm() for v in params if v.grad is not None]))
            if not clipped <= 1.00001:
                raise FloatingPointError("Clip failed")
            self.opt.param_groups[0]["lr"] = rate(self.step+1)
            self.opt.step()
            return float(norm), float(clipped)
        norm, clipped = timed(stats,"optimizer",apply,self.device)
        self.step += 1
        stats.update(loss=loss, norm=norm, clipped=clipped, lr=rate(self.step), step=self.step)

    def advance(self, stats, batch_size=1):
        if self.validated != self.step // STEPS:
            raise ValueError("Full validation required at epoch boundary")
        keys = self.schedule()[self.step % STEPS]
        stats["keys"] = keys
        self.update([self.source.get(k,stats) for k in keys],stats,batch_size)

    def finish_epoch(self, directory, validator=None):
        from .metrics import validate
        if self.step % STEPS or self.validated + 1 != self.step // STEPS:
            raise ValueError("Not a pending validation boundary")
        metrics = (validator or validate)(self)
        if metrics.get("partial",False) or not math.isfinite(metrics["score"]):
            raise ValueError("Selection requires complete finite validation")
        score = metrics["score"]
        self.validated += 1
        improved = score < self.best
        self.stale = 0 if improved else self.stale + 1
        if improved:
            self.best = score
            self.save(Path(directory)/"best.pt")
        self.save(Path(directory)/"latest.pt")
        return metrics

    def run(self, directory, *, updates, batch_size=1, checkpoint_every=10):
        """Yield update logs and complete selection metrics. Resume at an update boundary.

        An interrupted validation is repeated from the last pre-validation save.
        Callers explicitly supply the authorized additional update budget.
        """
        if updates < 0 or checkpoint_every < 1 or self.step + updates > LIMIT:
            raise ValueError("Invalid run budget")
        end = self.step + updates
        latest = Path(directory) / "latest.pt"
        while True:
            if self.validated < self.step // STEPS:
                yield {"epoch": self.step // STEPS, "validation": self.finish_epoch(directory)}
            if self.step >= end or self.stale >= TRAIN["schedule"]["early_stopping_patience_epochs"]:
                return
            row = {"epoch": self.epoch}
            self.advance(row, batch_size)
            if not self.step % checkpoint_every or not self.step % STEPS or self.step == end:
                self.save(latest)
            yield row
