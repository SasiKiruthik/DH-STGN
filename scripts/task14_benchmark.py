"""Paired cold and warm train-only preparation checks. Run as a module."""
import gc
import json
from dataclasses import fields, is_dataclass
from time import perf_counter

import numpy as np
import torch

from src.learning.training.inputs import Inputs, H, E, index, ROOT, GRAPHS
from src.learning.losses.training_weights import build_training_weights
from src.learning.losses.supervision_alignment import align_observations, gather_cohorts
from src.learning.losses.multitask_loss import MultitaskLoss, ObjectiveSettings


def equal(a, b):
    assert type(a) is type(b)
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif is_dataclass(a):
        for field in fields(a):
            equal(getattr(a, field.name), getattr(b, field.name))
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a,b):
            equal(x,y)
    elif hasattr(a, "to_dict"):
        equal(a.to_dict(), b.to_dict())
    elif isinstance(a, float) and np.isnan(a):
        assert np.isnan(b)
    else:
        assert a == b


def representatives():
    for family in (H,E):
        frame = index(family, "train").sort(["active_train_nodes","cutoff_minute"])
        for row in (0, len(frame)//2, len(frame)-1):
            yield (*frame.row(row), family)


def weights(sample, loss):
    _, _, issued, labels = sample
    aligned = align_observations(issued, labels, "cpu", "actual")
    cohorts = gather_cohorts(issued, labels, aligned, "cpu", "actual")
    return loss.weights(issued, aligned, cohorts)


if __name__ == "__main__":
    torch.set_num_threads(4)
    loss = MultitaskLoss(build_training_weights(ROOT, GRAPHS), ObjectiveSettings())
    for t, size, family in representatives():
        for repetition in range(3):
            for optimized in (False, True):
                gc.collect()
                start = perf_counter()
                source = Inputs(optimized)
                init = (perf_counter()-start)*1000
                for warm in (False, True):
                    stats = {}
                    start = perf_counter()
                    sample = source.get((t,family), stats)
                    elapsed = (perf_counter()-start)*1000
                    if not warm and not optimized:
                        ref = sample
                    equal(ref, sample)
                    equal(weights(ref,loss), weights(sample,loss))
                    print(json.dumps(dict(t=t, size=size, family=family, rep=repetition,
                                          optimized=optimized, warm=warm, init=init, ms=elapsed, **stats)))
                del source
