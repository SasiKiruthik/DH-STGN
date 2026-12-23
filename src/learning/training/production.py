"""Bounded epoch orchestration with ordered prefetch and recovery."""
from pathlib import Path
from time import perf_counter

from .engine import STEPS, LIMIT, Trainer
from .fast_validation import full_validation
from .inputs import TRAIN
from .store import prefetch
from .staging import stage, backward


class ValidationInterrupted(Exception):
    """Preserve the pre-validation checkpoint until all validation graphs finish."""


class Production(Trainer):
    def __init__(self, source, seed, batch_size=1, device="cuda"):
        super().__init__(source,seed,device)
        if batch_size not in (1,2):
            raise ValueError("Expected batch one or two")
        self.batch_size = batch_size
        self.signature += ("production",source.version,batch_size)

    def prepare_update(self, keys):
        stats = dict(keys=keys,overlap=True)
        samples = [self.source.get(k,stats) for k in keys]
        start = perf_counter()
        prepared = stage(samples,self.loss,self.batch_size)
        stats["alignment_and_collation"] = (perf_counter()-start)*1000
        return prepared,stats

    def execute(self, directory, updates, every, log, stopping, validator=None):
        if every < 1 or updates < 0 or self.step+updates > LIMIT:
            raise ValueError("Invalid checkpoint cadence or update budget")
        end = self.step + updates
        latest = Path(directory)/"latest.pt"

        def progress(record):
            log(dict(validation_progress=record,step=self.step))
            if stopping():
                raise ValidationInterrupted()

        def validate(trainer):
            return full_validation(trainer,log=progress)

        while not stopping():
            if self.validated < self.step//STEPS:
                try:
                    result = self.finish_epoch(directory,validator or validate)
                except ValidationInterrupted:
                    break
                log(dict(step=self.step,validation=result))
                if stopping():
                    break
            if self.stale >= TRAIN["schedule"]["early_stopping_patience_epochs"] or self.step >= end:
                return
            epoch = self.epoch
            rows = self.schedule()[self.step % STEPS:min(STEPS,end-(epoch-1)*STEPS)]
            start = perf_counter()
            for samples,stats in prefetch(rows,self.prepare_update):
                if stopping():
                    break
                self.apply_update(backward(self,samples),stats)
                if self.step % every == 0 or self.step % STEPS == 0 or self.step == end:
                    self.save(latest)
                log(dict(epoch=epoch,wall=perf_counter()-start,**stats))
                start = perf_counter()
                if stopping():
                    break
        self.save(latest)
        log(dict(interrupted=True,step=self.step))
