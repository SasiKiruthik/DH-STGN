"""Bounded Task 14 only. Run python -B -u -m scripts.task14 diagnostic or pilot."""
import argparse
import gc
import json
from time import perf_counter

import torch

from scripts.task14_benchmark import representatives
from src.data_preparation.preprocessing import process_peak_rss
from src.learning.training.engine import Trainer, restore_rng, rng
from src.learning.training.inputs import Inputs, H, E, ROOT
from src.learning.training.metrics import evaluate, validate

DIR = ROOT / "artifacts/checkpoints/task14"
MB = 2**20


def log(**values):
    print(json.dumps(values,allow_nan=False),flush=True)


def profile(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    stats = {}
    fn(stats)
    torch.cuda.synchronize()
    stats.update(wall=perf_counter()-start,allocated=torch.cuda.max_memory_allocated()/MB,
                 reserved=torch.cuda.max_memory_reserved()/MB,ram=process_peak_rss()/MB,
                 free=torch.cuda.mem_get_info()[0]/MB)
    log(**stats)
    return stats


def flat(model, grad=False):
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten()
                      if grad else p.detach().flatten() for p in model.parameters()]).cpu()


def diagnostic(trainer):
    keys = list(representatives())
    log(representatives=keys)
    samples = [trainer.source.get((t,f),{}) for t,_,f in keys]
    fixed = [samples[j] for j in (0,3,2,5)]
    model = trainer.model
    initial = flat(model)
    log(before=evaluate(trainer,fixed))
    # Same train-mode dropout stream in both traversals, fixed parameters.
    model.train()
    state = rng()
    a = trainer.gradients(fixed,{})
    grad = flat(model,True)
    peak = torch.cuda.max_memory_reserved()/MB
    free = torch.cuda.mem_get_info()[0]/MB
    log(single_peak=peak,free=free)
    if free < 4*peak+2048:
        raise RuntimeError("Insufficient reference headroom")
    restore_rng(state)
    b = trainer.gradients(fixed,{},reference=True)
    other = flat(model,True)
    log(accumulated=a,reference=b,grad_max=float((grad-other).abs().max()),
        grad_relative=float((grad-other).norm()/other.norm()))
    torch.testing.assert_close(grad,other,atol=2e-5,rtol=1e-4)
    torch.cuda.empty_cache()
    first = profile(lambda s: trainer.update(fixed,s))
    assert not torch.equal(initial,flat(model))
    trainer.save(DIR/"interruption.pt")
    profile(lambda s: trainer.update(fixed,s))
    expected = flat(model)
    trainer.resume(DIR/"interruption.pt")
    profile(lambda s: trainer.update(fixed,s))
    actual = flat(model)
    log(resume_max=float((actual-expected).abs().max()),equal=torch.equal(actual,expected))
    torch.testing.assert_close(actual,expected,atol=2e-5,rtol=1e-4)
    gc.collect()
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]/MB
    log(free=free,required=2*first["reserved"]+2048)
    trainer.save(DIR/"subset.pt")
    if free > 2*first["reserved"]+2048:
        for order in ((1,4,2,5),(0,1,3,4)):
            log(order=order)
            profile(lambda s: trainer.update([samples[j] for j in order],s,2))
        # Keep the subset trajectory independent of the profiling pairs.
        trainer.resume(DIR/"subset.pt")
    while trainer.step < 10:
        profile(lambda s: trainer.update(fixed,s))
    log(after=evaluate(trainer,fixed),parameter_delta=float((flat(model)-initial).norm()))


def pilot(trainer):
    start = perf_counter()
    for _ in range(4):
        profile(trainer.advance)
    elapsed = perf_counter()-start
    trainer.save(DIR/"pilot.pt")
    log(training_seconds=elapsed,graphs_per_second=16/elapsed)
    start = perf_counter()
    metrics = validate(trainer,{H:3,E:12})
    log(validation=metrics,validation_seconds=perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("diagnostic","pilot"))
    args = parser.parse_args()
    (diagnostic if args.mode == "diagnostic" else pilot)(Trainer(Inputs()))
