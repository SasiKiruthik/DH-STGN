"""Task 15C gates. Adapted from the accepted Task 15B audit for fresh runs only."""
import sys
import shutil
import csv
import json
import math
from datetime import datetime
from statistics import mean
from zipfile import ZipFile

import torch

from scripts.validate_learning_environment import verify_frozen, memory_status
from src.learning.training.store import fingerprint
from src.learning.training.inputs import RELEASE
from src.learning.training.engine import STEPS, LIMIT, plan, rate
from src.learning.training.inputs import ROOT, TRAIN, H, E
from src.learning.training.production import Production
from src.learning.training.store import Store
from src.validation.release import sha

REPORTS = ROOT/"reports/learning"
BASE = ROOT/"artifacts/checkpoints/production"


def verify():
    assert __debug__
    expected = {"best.pt":"993bc25d8c2c28ca12fc21be9d55c4b08e630915956125e0c3fd009034273e70",
                "latest.pt":"b5a5a4dee66694fe5b7156325002f4458d47da7b9229c23e57573c04cc5cf454"}
    expected.update(json.loads((REPORTS/"task15b_measurements.json").read_text())["log_hashes"])
    for name, digest in expected.items():
        assert sha(BASE/"seed42"/name)==digest, name
    pins = json.loads((REPORTS/"task15a_measurements.json").read_text())["fingerprints"]
    for name,digest in pins.items():
        if name.startswith("scripts"):
            assert sha(ROOT/name)==digest, name
    assert fingerprint()=="b088769ec9f9143ce3b756d53b4343d69d4201b31f9d85b9d46cf56d051d9a65"
    assert LIMIT==9650 and STEPS==193 and TRAIN["schedule"]["early_stopping_patience_epochs"]==8
    release = verify_frozen()
    print(release, expected, fingerprint())
    assert release["freeze_sha256"]==RELEASE
    disk,ram = shutil.disk_usage(ROOT).free,memory_status()[1]
    assert torch.cuda.is_available()
    free = torch.cuda.mem_get_info()[0]
    print(torch.cuda.get_device_name(),disk,ram,free)
    assert disk>5*2**30 and ram>10*2**30 and free>4*2**30


def utc(row):
    return datetime.fromisoformat(row["utc"])


def hit_rate(data, name):
    values = data[name]
    return values["hits"]/max(1,values["hits"]+values["misses"])


def audit(seed):
    DIR = BASE/f"seed{seed}"
    def rows(name):
        return [json.loads(x) for x in (DIR/f"{name}.jsonl").read_text(encoding="utf8").splitlines()]
    progress, saves, samples = map(rows, ("progress","checkpoints","gpu"))
    starts = [r for r in progress if "arguments" in r]
    assert len(starts)==1 and starts[0]["start_step"]==0
    assert starts[0]["arguments"]==dict(run=f"seed{seed}",seed=seed,batch_size=1,epochs=50,
                                        checkpoint_every=10,prime=True,resume=False,updates=None)
    assert [r["begin_updates"] for r in progress if "begin_updates" in r]==[9650]
    assert not any("error" in r or r.get("interrupted") for r in progress)
    trainer = Production(Store(),seed,1)
    assert sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)==2171943
    summaries = []
    best, stale, selected = math.inf,0,0
    updates = []
    elapsed = 0.
    for row in progress:
        if "begin_updates" in row:
            start = utc(row)
        if "terms" in row:
            updates.append(row)
        if "validation" not in row:
            continue
        epoch = len(summaries)+1
        assert epoch <= 50 and stale < 8 and len(updates) == STEPS
        coeff = trainer.loss.settings.coefficients(epoch)
        for j,(u,keys) in enumerate(zip(updates,plan(trainer.inventory.cutoffs,seed,epoch),strict=True)):
            step = (epoch-1)*STEPS+j+1
            assert u["epoch"] == epoch and u["step"] == step and u["lr"] == rate(step)
            assert list(map(tuple,u["keys"])) == keys and u["coefficients"] == coeff
            assert u["terms"]["independent_departure"] == 0
            assert all(math.isfinite(v) for v in (*u["terms"].values(),u["loss"],u["norm"],u["clipped"]))
            assert abs(u["clipped"]-min(1,u["norm"])) < 1e-5
            assert math.isclose(u["loss"],sum(v*coeff[k] for k,v in u["terms"].items()),abs_tol=1e-10)
        v = row["validation"]
        assert not v["partial"] and v["graphs"] == 3294 and row["step"] == epoch*STEPS
        assert v["visits"] == {H:41181,E:47109} and v["issues"] == {H:82099,E:128136}
        assert v["station_counts"] == {"1":37321,"2":37318,"3":37298}
        score = sum(v["visit"].values())/4+sum(v["station"].values())/6
        assert math.isfinite(score) and math.isclose(score,v["score"],abs_tol=1e-12)
        if score < best:
            selected,best,stale = epoch,score,0
        else:
            stale += 1
        train_end, end = utc(updates[-1]),utc(row)
        train_seconds = (train_end-start).total_seconds()
        seconds = (end-start).total_seconds()
        elapsed += seconds
        readings = [r for r in samples if start<=utc(r)<end and "util" in r]
        summary = dict(epoch=epoch,step=row["step"],score=score,best_epoch=selected,best_score=best,stale=stale,
                       hourly=v["visit"][H],event=v["visit"][E],**{"H"+k:y for k,y in v["station"].items()},
                       hourly_issue=v["issue"][H],event_issue=v["issue"][E],
                       train_s=train_seconds,validation_s=v["seconds"],epoch_s=seconds,graphs_s=772/train_seconds,
                       lr_start=updates[0]["lr"],lr_end=updates[-1]["lr"],hierarchy_weight=coeff["hierarchy"],
                       loss=mean(u["loss"] for u in updates),**{k:mean(u["terms"][k] for u in updates) for k in coeff},
                       norm=mean(u["norm"] for u in updates),max_norm=max(u["norm"] for u in updates),
                       clipped=mean(u["clipped"] for u in updates),clip_count=sum(u["norm"]>1 for u in updates),
                       gpu_util=mean(r["util"] for r in readings) if readings else None,
                       max_temp=max((r["temp"] for r in readings),default=None))
        summaries.append(summary)
        updates = []
        start = end
    n = len(summaries)
    assert not updates and n > 1 and (stale==8 or n*STEPS==LIMIT)
    assert progress[-1]["validated"]==n and progress[-1]["final_step"]==n*STEPS and progress[-1]["stale"]==stale
    assert set(range(10,n*STEPS+1,10)) <= {r["step"] for r in saves if r["file"]=="latest.pt"}
    assert {r["validated"] for r in saves if r["file"]=="best.pt"} == {s["epoch"] for s in summaries if s["epoch"]==s["best_epoch"]}
    files = {}
    for name,num in (("best.pt",selected),("latest.pt",n)):
        path = DIR/name
        save = next(r for r in reversed(saves) if r["file"]==name)
        assert sha(path)==save["sha256"] and path.stat().st_size==save["size"]
        with ZipFile(path) as archive:
            assert archive.testzip() is None
        trainer.resume(path)
        assert trainer.validated==num and trainer.step==num*STEPS and trainer.best==best
        assert trainer.stale==summaries[num-1]["stale"]
        assert all(p.isfinite().all() for p in trainer.model.parameters())
        assert all(x.isfinite().all() for state in trainer.opt.state.values() for x in state.values() if torch.is_tensor(x))
        files[name] = save
    cache = [r["cache"] for r in progress if "cache" in r]
    gpu = [r for r in samples if "util" in r]
    result = dict(epochs=summaries,selected=selected,best=best,stale=stale,early_stopped=stale==8,
                  seconds=elapsed,train_s=sum(s["train_s"] for s in summaries),
                  validation_s=sum(s["validation_s"] for s in summaries),
                  priming_s=sum(r.get("prime_seconds",0.) for r in progress),
                  gpu_samples=len(gpu),gpu_errors=len(samples)-len(gpu),gpu_util=mean(r["util"] for r in gpu),
                  peak_temp=max(r["temp"] for r in gpu),ram_max=max(c["peak_GiB"] for c in cache),
                  free_min=min(c["low_GiB"] for c in cache),cache=cache[-1],
                  history_hits=hit_rate(cache[-1],"nodes"),station_hits=hit_rate(cache[-1],"station"),
                  peak_bytes={k:max(r["gpu"][k] for r in progress) for k in ("allocated_peak","reserved_peak")},
                  checkpoint_count=len(saves),checkpoint_seconds=sum(r["seconds"] for r in saves),files=files,
                  log_hashes={p.name:sha(p) for p in DIR.glob("*.jsonl")})
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    verify()
    if len(sys.argv)==1:
        sys.exit(0)
    seed = int(sys.argv[1])
    assert seed in (123,2026)
    result = audit(seed)
    with (REPORTS/f"task15c_seed{seed}_epochs.csv").open("x",newline="",encoding="utf8") as out:
        writer = csv.DictWriter(out,fieldnames=list(result["epochs"][0]))
        writer.writeheader()
        writer.writerows(result["epochs"])
    with (REPORTS/f"task15c_seed{seed}_measurements.json").open("x",encoding="utf8") as out:
        json.dump(result,out,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!="epochs"}))
