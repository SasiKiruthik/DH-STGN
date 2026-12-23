"""Four seed-42 updates per throughput case. Separate fixed subset is bounded at 24."""
import argparse
import gc
from time import perf_counter

import numpy as np
import torch

from scripts.task14 import flat
from scripts.task14_benchmark import representatives
from scripts.task14g import monitor, log
from src.learning.training.engine import Trainer, restore_rng, rng
from src.learning.training.inputs import Inputs, E
from src.learning.training.metrics import evaluate
from src.learning.training.production import Production
from src.learning.training.staging import stage, backward, tensors
from src.learning.training.store import Store, prefetch


def measure(source,keys):
    stats = {}
    start = perf_counter()
    samples = [source.get(k,stats) for k in keys]
    stats.update(keys=keys,ms=(perf_counter()-start)*1000)
    return samples,stats


def train(source, size):
    trainer = Production(source,42,size) if isinstance(source,Store) else Trainer(source)
    plan = trainer.schedule()[:4]
    if size == 2 and torch.cuda.mem_get_info()[0] < 6*2**30:
        raise MemoryError("Insufficient paired headroom")
    log(dict(batch=size,optimized=isinstance(source,Store),plan=plan))
    def load(keys):
        samples,stats = measure(source,keys)
        if isinstance(source,Store):
            start = perf_counter()
            samples = stage(samples,trainer.loss,size)
            stats["stage_ms"] = (perf_counter()-start)*1000
        return samples,stats
    with monitor():
        start = perf_counter()
        stream = prefetch(plan,load) if isinstance(source,Store) else map(load,plan)
        for data,stats in stream:
            if isinstance(source,Store):
                stats["overlap"] = True
                trainer.apply_update(backward(trainer,data),stats)
            else:
                trainer.update(data,stats,size)
            log(stats)
        torch.cuda.synchronize()
        seconds = perf_counter()-start
        log(dict(seconds=seconds,gps=16/seconds))
    if isinstance(source,Store):
        log(source.report())


def subset():
    source = Store()
    t = Trainer(source)
    keys = [(m,f) for m,_,f in representatives()]
    samples,_ = measure(source,[keys[i] for i in (0,3,2,5)])
    log(dict(before=evaluate(t,samples)))
    t.model.train()
    # Validate both collation modes with identical dropout streams within each comparison.
    state = rng()
    for size in (1,2):
        if size == 2 and torch.cuda.mem_get_info()[0] < 6*2**30:
            raise MemoryError("Insufficient paired headroom")
        restore_rng(state)
        ref = t.gradients(samples,{},size)
        g = flat(t.model,True)
        restore_rng(state)
        prepared = stage(samples,t.loss,size)
        actual = backward(t,prepared)
        other = flat(t.model,True)
        log(dict(batch=size,original=ref,staged=actual,grad_max=float((g-other).abs().max()),
                 relative=float((g-other).norm()/g.norm())))
        torch.testing.assert_close(g,other,rtol=1e-4,atol=2e-5)
        np.testing.assert_allclose(ref,actual,rtol=1e-5)
    restore_rng(state)
    prepared = stage(samples,t.loss,1)
    # Measure pinning plus transfer as well as transfer alone.
    for pin in (False,True):
        timings = []
        for _ in range(6):
            torch.cuda.synchronize()
            start = perf_counter()
            history = samples[0][1]
            if pin:
                history = tensors(history,lambda x:x.pin_memory())
            mid = perf_counter()
            moved = tensors(history,lambda x:x.to("cuda",non_blocking=True))
            torch.cuda.synchronize()
            stop = perf_counter()
            timings.append([(stop-mid)*1000,(stop-start)*1000])
            del moved
        log(dict(pin=pin,transfer_and_total_ms=timings))
    with monitor():
        start = perf_counter()
        for _ in range(24):
            stats = {}
            t.apply_update(backward(t,prepared),stats)
            log(stats)
        log(dict(after=evaluate(t,samples),elapsed=perf_counter()-start))


def optimized():
    s = Store()
    log(s.report())
    # Graph and train histories remain cold. Only hour-level station blocks are primed.
    log(dict(prime_seconds=s.prime(),cache=s.report()))
    for size in (1,2):
        s.nodes.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
        train(s,size)


def cpu():
    # Same unique samples in each design, then one immediate whole-sequence replay.
    keys = [(t,f) for t,_,f in representatives()] + [(24269,E),(24270,E)]
    for typ in (Inputs,Store):
        gc.collect()
        source = typ()
        for warm in (False,True):
            for key in keys:
                data,stats = measure(source,[key])
                log(dict(source=typ.__name__,warm=warm,**stats))
                del data
        if typ is Store:
            log(source.report())
        del source


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case",choices=("baseline","optimized","subset","cpu"))
    torch.set_num_threads(4)
    case = parser.parse_args().case
    if case == "baseline":
        train(Inputs(),1)
    else:
        {"optimized":optimized,"subset":subset,"cpu":cpu}[case]()
