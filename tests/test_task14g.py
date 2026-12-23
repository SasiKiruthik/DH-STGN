from types import SimpleNamespace

import pytest
import torch

from scripts.train_dhstgn import arguments
from scripts.task14_benchmark import equal
from src.learning.training.engine import STEPS, rate
from src.learning.training.fast_validation import validation_keys
from src.learning.training.inputs import H, E
from src.learning.training.production import Production, ValidationInterrupted
from src.learning.training.store import Store, prefetch
from src.learning.training.staging import stage, tensors


def test_complete_chronology():
    keys = validation_keys()
    assert len(keys) == len(set(keys)) == 3294
    assert [t for t,f in keys] == sorted(t for t,f in keys)
    assert sum(f==H for t,f in keys) == 54
    assert sum(f==E for t,f in keys) == 3240


@pytest.mark.parametrize("args",[[],["--epochs","1","--updates","2"],["--updates","0"],
                                ["--updates","1","--seed","2"],["--epochs","1","--run","../bad"]])
def test_cli_refuses_ambiguous_budget_or_unsafe_directory(args):
    with pytest.raises(SystemExit):
        arguments(["--run","unit","--seed","42",*args])


def test_cli_resume():
    args = arguments(["--run","seed-42","--seed","42","--updates","3","--resume"])
    assert args.updates == 3 and args.resume and args.batch_size == 1


def test_prefetch_order_and_error_propagation():
    assert list(prefetch([],str)) == []
    assert list(prefetch([2,0,1],str)) == ["2","0","1"]
    with pytest.raises(ZeroDivisionError):
        list(prefetch([1,0],lambda n:1/n))


def test_forbid_autograd_and_unbalanced_staging():
    with pytest.raises(ValueError):
        tensors((torch.ones(1,requires_grad=True),),lambda x:x)
    sample = (SimpleNamespace(identity=SimpleNamespace(family=H)),)
    with pytest.raises(ValueError):
        stage([sample]*4,None,1)


def boundary():
    t = Production.__new__(Production)
    t.seed = 42
    t.signature = ("unit",42)
    t.step,t.stale,t.validated,t.best = STEPS,0,0,float("inf")
    t.model = torch.nn.Linear(2,1)
    t.opt = torch.optim.AdamW(t.model.parameters(),lr=rate(STEPS))
    return t


def test_pending_validation_recovery(tmp_path):
    t = boundary()
    latest = tmp_path/"latest.pt"
    t.save(latest)
    def interrupt(trainer):
        raise ValidationInterrupted()
    logs = []
    t.execute(tmp_path,0,1,logs.append,lambda:False,interrupt)
    assert logs[-1]["interrupted"] and t.validated == 0
    u = boundary()
    u.resume(latest)
    u.execute(tmp_path,0,1,logs.append,lambda:False,lambda trainer:{"score":4.})
    v = boundary()
    v.resume(latest)
    assert v.best == 4 and v.step == STEPS and v.validated == 1 and v.epoch == 2
    v.execute(tmp_path,0,1,logs.append,lambda:False,lambda t:pytest.fail("duplicate validation"))
    assert (tmp_path/"best.pt").exists()


def test_reject_partial_selection(tmp_path):
    t = boundary()
    with pytest.raises(ValueError):
        t.finish_epoch(tmp_path,lambda trainer:dict(partial=True,score=1.))
    assert t.validated == 0 and not (tmp_path/"best.pt").exists()


def test_ordered_budget_and_recovery_with_real_optimizer(monkeypatch,tmp_path):
    # A tiny model exercises exactly the production outer loop without a dataset run.
    def make():
        t = boundary()
        t.step = 0
        t.opt.param_groups[0]["lr"] = rate(1)
        t.device = torch.device("cpu")
        t.schedule = lambda: list(range(STEPS))
        t.prepare_update = lambda key:(key,{"key":key})
        return t
    def fake_backward(trainer,key):
        trainer.opt.zero_grad(set_to_none=True)
        loss = trainer.model(torch.rand(1,2)).square().sum()
        loss.backward()
        return float(loss.detach())
    monkeypatch.setattr("src.learning.training.production.backward",fake_backward)
    first = make()
    first.save(tmp_path/"start.pt")
    logs = []
    first.execute(tmp_path,3,2,logs.append,lambda:False)
    expected = [p.detach().clone() for p in first.model.parameters()]
    assert [x["key"] for x in logs] == [0,1,2]
    second = make()
    second.resume(tmp_path/"start.pt")
    second.execute(tmp_path,3,2,lambda row:None,lambda:second.step == 1)
    resumed = make()
    resumed.resume(tmp_path/"latest.pt")
    assert resumed.step == 1
    resumed.execute(tmp_path,2,1,lambda row:None,lambda:False)
    for x,y in zip(expected,resumed.model.parameters(),strict=True):
        torch.testing.assert_close(x,y,rtol=0,atol=0)


def test_guard_rejects_low_memory(monkeypatch):
    from src.learning.training import store
    monkeypatch.setattr(store,"memory_status",lambda:(64*2**30,9*2**30))
    with pytest.raises(MemoryError):
        store.guard()


def test_store_future_and_supervision_isolation(monkeypatch):
    source = Store()
    minute = 13800
    g,h,i,y = source.get((minute,E),{})
    assert source.loader._station_cache(minute//60) is source.loader._station_cache(minute//60)
    updates = source.loader.index.updates
    values = updates["latest_arrival_delay_minutes"].copy()
    values[updates["event_minute"] >= minute] += 55
    monkeypatch.setitem(updates,"latest_arrival_delay_minutes",values)
    y.train.tensors["arrival_delay_minutes"].fill_(999)
    source.nodes.cache_clear()
    source.loader._station_cache.cache_clear()
    monkeypatch.setattr(source.loader,"get_train_supervision",lambda ids:pytest.fail("supervision leak"))
    equal(i,source.issue.issue(g))
    equal(h,source.cached((minute,E),g))
    assert all((x<0).all() for x in h.offsets.values())
    with pytest.raises(ValueError):
        source.get((minute,E),{},"validation")
    with pytest.raises(ValueError):
        source.supervision([-999])
