"""Read-only telemetry around the accepted trainer. No parameter or RNG updates."""
import json
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import Event, Thread
from time import perf_counter
from zipfile import ZipFile

import torch

from src.learning.training.production import Production
from src.validation.release import sha


def now():
    return datetime.now(timezone.utc).isoformat()


class MonitoredProduction(Production):
    def __init__(self, source, seed, batch_size, directory):
        super().__init__(source,seed,batch_size)
        self.directory = directory
        self.terms = []

    def checked(self, pred, obj):
        result = super().checked(pred,obj)
        self.terms.append({k:v.detach() for k,v in obj.normalized.items()})
        return result

    def apply_update(self, loss, stats):
        names = list(self.terms[0])
        totals = torch.stack([torch.stack([row[k] for k in names]) for row in self.terms]).sum(0)
        self.terms.clear()
        stats["terms"] = dict(zip(names,totals.tolist()))
        stats["coefficients"] = self.loss.settings.coefficients(self.epoch)
        super().apply_update(loss,stats)
        if not torch.stack([v.detach().isfinite().all() for v in self.model.parameters()]).all():
            raise FloatingPointError("Nonfinite parameter after optimizer step")

    def save(self, path):
        start = perf_counter()
        super().save(path)
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise IOError("Checkpoint CRC failure")
        row = dict(utc=now(),file=path.name,step=self.step,validated=self.validated,
                   size=path.stat().st_size,sha256=sha(path),seconds=perf_counter()-start)
        with (self.directory/"checkpoints.jsonl").open("a",encoding="utf8") as out:
            print(json.dumps(row),file=out)


def resources():
    return dict(allocated_peak=torch.cuda.max_memory_allocated(),
                reserved_peak=torch.cuda.max_memory_reserved(),
                free=torch.cuda.mem_get_info()[0])


@contextmanager
def monitor(directory):
    done = Event()
    def watch():
        with (directory/"gpu.jsonl").open("a",encoding="utf8") as out:
            while not done.is_set():
                try:
                    data = subprocess.check_output(["nvidia-smi","-i","0",
                        "--query-gpu=utilization.gpu,temperature.gpu,memory.used",
                        "--format=csv,noheader,nounits"],text=True,timeout=10,
                        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                    util,temp,used = map(int,data.strip().split(","))
                    row = dict(util=util,temp=temp,used_MiB=used)
                except (OSError,ValueError,subprocess.SubprocessError) as exc:
                    row = dict(error=str(exc))
                print(json.dumps(dict(utc=now(),**row)),file=out,flush=True)
                done.wait(5)
    worker = Thread(target=watch,daemon=True)
    worker.start()
    try:
        yield
    finally:
        done.set()
        worker.join()
