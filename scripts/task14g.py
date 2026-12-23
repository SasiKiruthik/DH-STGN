"""Bounded Task 14G runs. Logs are JSON lines. No production training."""
import argparse
import cProfile
import json
import pstats
import subprocess
import threading
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch

from scripts.task14 import flat
from scripts.task14_benchmark import equal, representatives, weights
from src.learning.training.engine import Trainer, rng, restore_rng
from src.learning.training.fast_validation import full_validation, validation_keys, prepare, predict
from src.learning.training.inputs import Inputs, H, E, ROOT
from src.learning.training.metrics import evaluate, Metrics
from src.learning.training.store import Store, prefetch
from src.data_preparation.preprocessing import process_peak_rss

MB = 2**20


def log(row):
    print(json.dumps(row,allow_nan=False),flush=True)


@contextmanager
def monitor():
    stop = threading.Event()
    utilization = []
    def run():
        while not stop.wait(2):
            value = subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits","-i","0"],text=True,timeout=10,
                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            utilization.append(int(value.strip()))
    thread = threading.Thread(target=run,daemon=True)
    torch.cuda.reset_peak_memory_stats()
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        log(dict(gpu_samples=len(utilization),utilization=float(np.mean(utilization)) if utilization else None,
                 allocated=torch.cuda.max_memory_allocated()/MB,reserved=torch.cuda.max_memory_reserved()/MB,
                 ram=process_peak_rss()/MB,free=torch.cuda.mem_get_info()[0]/MB))


def profile_summary(profile):
    wanted = {"get_graph_snapshot","convert","_station_at","_train_at","get_node_snapshot","_alignment",
              "node_fields","issue","retrieve","get_train_supervision","collect","align","cohorts","weights",
              "prepare","_categories","_service_at","_timing","get_hierarchical_alignment"}
    return {f"{file.split(chr(92))[-1]}:{name}":[calls,round(cum*1000,3)]
            for (file,line,name),(_,calls,own,cum,_) in pstats.Stats(profile).stats.items() if name in wanted}


def compare(trainer):
    source = trainer.source
    ref = Inputs()
    rep = [(t,f) for t,_,f in representatives()]
    keys = validation_keys()
    val = [keys[j] for j in (0,1,2,3,1647,1648,3292,3293)]
    for label,group in (("train",rep+[rep[-1],rep[-1]]),("validation",val)):
        for j,k in enumerate(group):
            a,b = {},{}
            profile = cProfile.Profile()
            with profile:
                left = ref.get(k,a,label)
            right = source.get(k,b,label)
            equal(left,right)
            if label == "train":
                equal(weights(left,trainer.loss),weights(right,trainer.loss))
            log(dict(key=k,split=label,original=a,optimized=b,profile=profile_summary(profile)))
    model = trainer.model
    state = rng()
    for name,loader in (("original",ref),("optimized",source)):
        samples = [loader.get(rep[i],{}) for i in (0,3,2,5)]
        model.train()
        restore_rng(state)
        stats = {}
        with cProfile.Profile() as profile:
            loss = trainer.gradients(samples,stats)
        grad = flat(model,True)
        log(dict(source=name,loss=loss,profile=profile_summary(profile),stats=stats))
        if loader is ref:
            expected,expected_loss = grad,loss
        else:
            torch.testing.assert_close(grad,expected,atol=2e-5,rtol=1e-4)
            np.testing.assert_allclose(loss,expected_loss,rtol=1e-5)
            log(dict(gradient_max=float((grad-expected).abs().max())))
    trainer.opt.zero_grad(set_to_none=True)
    model.eval()
    reference = evaluate(trainer,(ref.get(k,{},"validation") for k in val))
    metrics = Metrics()
    maximum = 0.
    for j in range(0,len(val),2):
        group = val[j:j+2]
        paired = list(predict(trainer,prepare(source,group,{})))
        for key,row in zip(group,paired,strict=True):
            single, = predict(trainer,prepare(ref,[key],{}))
            for idx in (2,4):
                np.testing.assert_allclose(row[idx],single[idx],atol=.001,rtol=1e-4)
                maximum = max(maximum,max(np.abs(np.subtract(row[idx],single[idx])),default=0.))
            metrics.record(*row)
    result = metrics.result()
    np.testing.assert_allclose(result["score"],reference["score"],atol=.001,rtol=1e-4)
    log(dict(reference=reference,paired=result,max_error_delta=maximum,store=source.report()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("compare","validation"))
    mode = parser.parse_args().mode
    trainer = Trainer(Store())
    trainer.resume(ROOT/"artifacts/checkpoints/task14/pilot.pt")
    if mode == "compare":
        compare(trainer)
    else:
        with monitor():
            log(full_validation(trainer,log,audit=True))
        log(trainer.source.report())
