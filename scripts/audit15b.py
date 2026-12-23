"""Audit the completed seed-42 run without updates, prediction or held-out evaluation."""
import csv
import json
import math
from datetime import datetime
from statistics import mean
from zipfile import ZipFile

import torch

from scripts.audit15a import DIR, rows
from src.learning.training.engine import STEPS, LIMIT, plan, rate
from src.learning.training.inputs import ROOT, TRAIN, H, E
from src.learning.training.production import Production
from src.learning.training.store import Store
from src.validation.release import sha

REPORTS = ROOT/"reports/learning"
CHECKPOINT = "3b41eb8bf1140e0d301ae4702a53b0802efd0dcdc9865c4342f48167d65958ce"


def utc(row):
    return datetime.fromisoformat(row["utc"])


def hit_rate(data, name):
    values = data[name]
    return values["hits"]/max(1,values["hits"]+values["misses"])


def audit():
    progress, saves, samples = map(rows, ("progress","checkpoints","gpu"))
    starts = [r for r in progress if "arguments" in r]
    assert starts[0]["start_step"] == 0 and starts[1]["start_step"] == 193
    assert all(r["signature"] == starts[0]["signature"] for r in starts)
    assert all(r["arguments"]["seed"] == 42 and r["arguments"]["batch_size"] == 1
               and r["arguments"]["checkpoint_every"] == 10 and r["arguments"]["prime"] for r in starts)
    assert sha(DIR/"epoch01.pt") == CHECKPOINT
    trainer = Production(Store(),42,1)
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
        for j,(u,keys) in enumerate(zip(updates,plan(trainer.inventory.cutoffs,42,epoch),strict=True)):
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
    result = audit()
    with (REPORTS/"task15b_epochs.csv").open("x",newline="",encoding="utf8") as out:
        writer = csv.DictWriter(out,fieldnames=list(result["epochs"][0]))
        writer.writeheader()
        writer.writerows(result["epochs"])
    with (REPORTS/"task15b_measurements.json").open("x",encoding="utf8") as out:
        json.dump(result,out,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!="epochs"}))
