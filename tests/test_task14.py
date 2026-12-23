import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.learning.training.engine import Trainer, rate, plan, STEPS, LIMIT
from src.learning.training.inputs import Inputs, H, E, index, TRAIN, DESIGN
from src.learning.training.metrics import Metrics
from src.learning.losses.multitask_loss import ObjectiveSettings

POOLS = {H:range(386), E:range(23160)}


@pytest.mark.parametrize("seed", TRAIN["seeds"])
def test_rotation(seed):
    first = plan(POOLS,seed,1)
    assert len(first) == STEPS and first == plan(POOLS,seed,1)
    assert all([f for _,f in row] == [H,E,H,E] for row in first)
    def keys(epoch,family):
        return {t for row in plan(POOLS,seed,epoch) for t,f in row if f == family}
    assert keys(1,H) == set(POOLS[H])
    assert len(keys(1,E)) == 386 and not keys(1,E) & keys(2,E)
    assert len(keys(61,E)) == 386


def test_schedule_and_coefficients():
    assert rate(1) == pytest.approx(.0003/386)
    assert rate(386) == pytest.approx(.0003)
    assert rate(387) < rate(386)
    assert rate(LIMIT) == pytest.approx(.00003)
    with pytest.raises(ValueError):
        rate(LIMIT+1)
    loss = ObjectiveSettings.from_config(DESIGN,TRAIN)
    assert [loss.coefficients(n)["hierarchy"] for n in range(1,10)] == [0,0,0,.02,.04,.06,.08,.1,.1]


def test_visit_before_family_and_horizon_macro():
    m = Metrics()
    m.record(H,[1,1,2],[2,4,9],[1,1,2,3],[2,4,6,9])
    with pytest.raises(ValueError):
        m.result()
    m.record(E,[1],[2],[],[])
    r = m.result()
    assert r["visit"][H] == 6 and r["issue"][H] == 5
    assert r["score"] == 5


def test_partition_guard():
    with pytest.raises(ValueError):
        index(E,"test")
    source = Inputs.__new__(Inputs)
    source.allowed = {(1,H):"validation"}
    with pytest.raises(ValueError):
        source.get((1,H),{})


def tiny():
    trainer = Trainer.__new__(Trainer)
    trainer.signature = (1,42)
    trainer.seed = 42
    trainer.step = trainer.validated = trainer.stale = 0
    trainer.best = float("inf")
    trainer.model = torch.nn.Linear(2,1)
    trainer.opt = torch.optim.AdamW(trainer.model.parameters(),lr=rate(1))
    return trainer


def test_resume_rng_and_reject_wrong_signature(tmp_path):
    t = tiny()
    path = tmp_path/"state.pt"
    t.save(path)
    def sample():
        return random.random(), np.random.rand(), torch.rand(1).item()
    expected = sample()
    u = tiny()
    u.resume(path)
    assert sample() == expected
    u.signature = (2,42)
    with pytest.raises(ValueError):
        u.resume(path)


def test_no_extra_accumulation_divisor_and_empty_graph():
    t = tiny()
    examples = [(SimpleNamespace(identity=SimpleNamespace(family=f)),x) for f,x in zip([H,E,H,E],[1.,2.,3.,0.])]
    def micro(samples,counts,stats):
        assert counts.hourly == counts.event == 2
        return SimpleNamespace(total=t.model.weight.sum()*samples[0][1])
    t.micro = micro
    t.device = "cpu"
    t.gradients(examples,{})
    assert torch.equal(t.model.weight.grad,torch.full_like(t.model.weight,6.))


def test_selection_tie_and_epoch_boundary(monkeypatch,tmp_path):
    t = tiny()
    monkeypatch.setattr("src.learning.training.metrics.validate",lambda trainer:{"score":7.})
    t.step = STEPS
    t.finish_epoch(tmp_path)
    t.step += STEPS
    t.finish_epoch(tmp_path)
    assert t.best == 7 and t.stale == 1
    assert torch.load(tmp_path/"best.pt",weights_only=True)["step"] == STEPS
    with pytest.raises(ValueError):
        t.finish_epoch(tmp_path)


def test_cached_history_equivalence_and_future_isolation(monkeypatch):
    from scripts.task14_benchmark import equal
    source = Inputs()
    key = (11580,H)
    graph, history, issued, labels = source.get(key,{})
    assert source.cached(key,graph) is history
    assert all((v < 0).all() for v in history.offsets.values())
    updates = source.loader.index.updates
    future = updates["event_minute"] >= key[0]
    changed = updates["latest_arrival_delay_minutes"].copy()
    changed[future] += 37
    monkeypatch.setitem(updates,"latest_arrival_delay_minutes",changed)
    labels.train.tensors["arrival_delay_minutes"].fill_(999)
    source.cache.clear()
    source.loader._station_cache.cache_clear()
    monkeypatch.setattr(source.loader,"get_train_supervision",lambda *args: pytest.fail("label leak"))
    equal(history,source.cached(key,graph))
    equal(issued,source.issue.issue(graph))


def test_run_handles_interrupted_validation_and_patience(monkeypatch,tmp_path):
    t = tiny()
    t.step, t.validated, t.stale, t.best = STEPS*9, 8, 7, 2.
    monkeypatch.setattr("src.learning.training.metrics.validate",lambda trainer:{"score":3.})
    assert list(t.run(tmp_path,updates=1)) == [{"epoch":9,"validation":{"score":3.}}]
    assert t.stale == 8 and t.step == STEPS*9
    with pytest.raises(ValueError):
        list(t.run(tmp_path,updates=LIMIT))
