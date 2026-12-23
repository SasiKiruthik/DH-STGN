"""Production entry point. Requires explicit training authorization and a budget."""
import argparse
import json
import signal
from datetime import datetime, timezone
from threading import Event

from scripts.validate_learning_environment import verify_frozen
from src.learning.training.engine import STEPS
from src.learning.training.inputs import ROOT, TRAIN
from scripts.production_monitor import MonitoredProduction, monitor, resources
from src.learning.training.store import Store


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=TRAIN["seeds"])
    p.add_argument("--run",required=True)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--prime",action="store_true",help="Prepare shared context and train station hours")
    p.add_argument("--checkpoint-every",type=int,default=10)
    p.add_argument("--batch-size",type=int,choices=(1,2),default=1)
    budget = p.add_mutually_exclusive_group(required=True)
    budget.add_argument("--updates",type=int,help="Additional complete updates")
    budget.add_argument("--epochs",type=int,help="Epoch boundaries to reach, counting a partial epoch")
    args = p.parse_args(argv)
    if (not args.run or not args.run.replace("-","").replace("_","").isalnum()
            or args.checkpoint_every < 1 or (args.updates if args.epochs is None else args.epochs) < 1):
        p.error("Invalid run identifier, cadence or budget")
    return args


def main():
    args = arguments()
    directory = ROOT/"artifacts/checkpoints/production"/args.run
    latest = directory/"latest.pt"
    if args.resume and not latest.is_file():
        raise FileNotFoundError(latest)
    release = verify_frozen()
    trainer = MonitoredProduction(Store(),args.seed,args.batch_size,directory)
    if args.resume:
        trainer.resume(latest)
    else:
        directory.mkdir(parents=True,exist_ok=False)
        trainer.save(latest)
    stop = Event()
    for signum in (signal.SIGINT,signal.SIGTERM):
        signal.signal(signum,lambda *_: stop.set())
    with monitor(directory), (directory/"progress.jsonl").open("a",encoding="utf8") as out:
        def log(row):
            row["gpu"] = resources()
            if "step" in row and row["step"] % 10 == 0 and "validation_progress" not in row:
                row["cache"] = trainer.source.report()
            data = json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),**row),allow_nan=False)
            print(data,file=out,flush=True)
            print(data,flush=True)
        log(dict(arguments=vars(args),release=release,signature=trainer.signature,start_step=trainer.step))
        if args.prime:
            log(dict(prime_seconds=trainer.source.prime(stop.is_set),cache=trainer.source.report()))
        updates = args.updates if args.epochs is None else args.epochs*STEPS-trainer.step%STEPS
        log(dict(begin_updates=updates))
        try:
            trainer.execute(directory,updates,args.checkpoint_every,log,stop.is_set)
        except Exception as exc:
            log(dict(failed_step=trainer.step,error=repr(exc)))
            raise
        log(dict(final_step=trainer.step,validated=trainer.validated,stale=trainer.stale,
                 cache=trainer.source.report()))


if __name__ == "__main__":
    main()
