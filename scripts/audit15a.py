"""Read-only seed42 epoch-one audit. Never advances the optimizer or runs evaluation."""
from datetime import datetime
import json
import math
from statistics import mean
from zipfile import ZipFile

import torch

from src.learning.training.engine import rate, plan
from src.learning.training.inputs import ROOT, H, E
from src.learning.training.production import Production
from src.learning.training.store import Store
from src.validation.release import sha

DIR = ROOT/"artifacts/checkpoints/production/seed42"


def rows(name):
    return [json.loads(x) for x in (DIR/f"{name}.jsonl").read_text(encoding="utf8").splitlines()]


def time(row):
    return datetime.fromisoformat(row["utc"])


def main():
    log = rows("progress")
    steps = [r for r in log if "terms" in r]
    assert [r["step"] for r in steps] == list(range(1,194))
    assert log[-1]["validated"] == 1 and log[-1]["final_step"] == 193
    validation, = [r["validation"] for r in log if "validation" in r]
    assert not validation["partial"] and validation["graphs"] == 3294
    score = sum(validation["visit"].values())/4+sum(validation["station"].values())/6
    assert math.isclose(score,validation["score"],abs_tol=1e-12)
    trainer = Production(Store(),42,1)
    expected = plan(trainer.inventory.cutoffs,42,1)
    for row,keys in zip(steps,expected,strict=True):
        assert row["epoch"] == 1 and list(map(tuple,row["keys"])) == keys
        assert row["lr"] == rate(row["step"])
        assert row["coefficients"] == trainer.loss.settings.coefficients(1)
        assert row["coefficients"]["hierarchy"] == row["terms"]["independent_departure"] == 0
        total = sum(row["terms"][k]*w for k,w in row["coefficients"].items())
        assert math.isfinite(total) and math.isclose(total,row["loss"],abs_tol=1e-10)
        assert math.isfinite(row["norm"]) and abs(row["clipped"]-min(1,row["norm"])) < 1e-5
    for family in H,E:
        assert len({t for r in steps for t,f in r["keys"] if f==family}) == 386
    saves = rows("checkpoints")
    assert [r["step"] for r in saves] == [0,*range(10,191,10),193,193,193]
    for entry in saves[-2:]:
        path = DIR/entry["file"]
        assert entry["sha256"] == sha(path) and entry["size"] == path.stat().st_size
        with ZipFile(path) as archive:
            assert archive.testzip() is None
        trainer.resume(path)
        assert trainer.step == 193 and trainer.epoch == 2 and trainer.validated == 1
        assert trainer.best == score and trainer.stale == 0
        assert all(p.isfinite().all() for p in trainer.model.parameters())
        assert all(x.isfinite().all() for v in trainer.opt.state.values() for x in v.values()
                   if torch.is_tensor(x))
    assert {v["file"] for v in saves[-2:]} == {"best.pt","latest.pt"}
    start, = [time(r) for r in log if "begin_updates" in r]
    end = time(steps[-1])
    training = (end-start).total_seconds()
    epoch = (time(log[-1])-start).total_seconds()
    readings = rows("gpu")
    def gpu(samples):
        valid = [x for x in samples if "util" in x]
        return dict(n=len(valid),errors=len(samples)-len(valid),mean=mean(x["util"] for x in valid),
                    max_temp=max(x["temp"] for x in valid),max_util=max(x["util"] for x in valid))
    def block(group):
        return dict(first=group[0]["step"],last=group[-1]["step"],loss=mean(x["loss"] for x in group),
                    terms={k:mean(x["terms"][k] for x in group) for k in steps[0]["terms"]})
    result = dict(train_seconds=training,graphs_per_second=772/training,epoch_seconds=epoch,
                  prime_seconds=log[1]["prime_seconds"],validation=validation,
                  gpu_train=gpu([x for x in readings if start<=time(x)<=end]),
                  gpu_validation=gpu([x for x in readings if time(x)>end]),gpu_all=gpu(readings),
                  aggregate=block(steps),trajectory=[block(steps[j:j+25]) for j in range(0,193,25)],
                  ranges={k:[min(r[k] for r in steps),mean(r[k] for r in steps),max(r[k] for r in steps)]
                          for k in ("norm","clipped","loss","lr","graph","history","labels","issue",
                                    "alignment_and_collation","wall")},
                  clipped_steps=sum(r["norm"]>1 for r in steps),cache=log[-1]["cache"],
                  gpu=log[-1]["gpu"],checkpoints=saves[-2:],checkpoint_seconds=sum(r["seconds"] for r in saves),
                  next_rate=rate(194),first=steps[0]["loss"],last=steps[-1]["loss"])
    print(json.dumps(result,allow_nan=False))


if __name__ == "__main__":
    main()
