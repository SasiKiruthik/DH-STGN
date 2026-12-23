"""Single-producer, process-local immutable history components. No persistent cache files."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from time import perf_counter

import numpy as np
import polars as pl

from scripts.validate_learning_environment import memory_status
from ...data_preparation.preprocessing import process_peak_rss
from .inputs import Inputs, H, E, ROOT, RELEASE

GIB = 2**30


def fingerprint():
    digest = sha256(RELEASE.encode())
    for path in sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("configs/*.*")]):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def guard():
    available = memory_status()[1]
    # The working-set ceiling conservatively includes model, allocator and loader.
    if available is None or available < 10*GIB or process_peak_rss() > 15*GIB:
        raise MemoryError("Stop before crossing RAM reserve or cache budget")
    return available


class Store(Inputs):
    def __init__(self):
        start = perf_counter()
        if guard() < 16*GIB:
            raise MemoryError("Insufficient startup headroom")
        super().__init__()
        self.limit = 0
        self.version = fingerprint(), self.adapter.contract.source_sha256
        self.low = guard()
        self.loader._station_cache = lru_cache(640)(self.loader._station_at)
        self.nodes = lru_cache(1536)(self.loader.get_node_snapshot)
        self.loader.get_node_snapshot = self.nodes
        self.tables = {}
        self.offsets = {}
        for family in (H,E):
            q = self.loader._supervision(family+"_train_queries").filter(
                pl.col("split").is_in(["train","validation"])).collect()
            # Stable order within cutoff. Keep retrospective outcomes in separate tables.
            q = q.sort("cutoff_minute",maintain_order=True).rechunk()
            self.tables[family] = q
            self.offsets[family] = q["cutoff_minute"].to_numpy()
            self.low = min(self.low,guard())
        ids = pl.concat([q.select("sample_id") for q in self.tables.values()])
        y = pl.concat([self.loader._supervision(f+"_train_supervision") for f in (H,E)])
        self.targets = y.join(ids.lazy(),on="sample_id",how="semi").sort("sample_id").collect().rechunk()
        self.ids = self.targets["sample_id"].to_numpy()
        if len(self.ids) != ids.height or not np.all(np.diff(self.ids)>0):
            raise ValueError("Supervision index mismatch")
        self.loader.get_train_forecast_queries = self.queries
        self.loader.get_train_supervision = self.supervision
        self.issue.routes = self.issue.routes.collect().lazy()
        self.issue.intervals = self.issue.intervals.filter(pl.col("split").is_in(["train","validation"])).collect().lazy()
        self.low = min(self.low,guard())
        self.seconds = perf_counter()-start

    def queries(self, cutoff, family):
        values = self.offsets[family]
        start,end = np.searchsorted(values,[cutoff,cutoff+1])
        return self.tables[family].slice(int(start),int(end-start))

    def supervision(self, sample_ids):
        ids = np.sort(np.asarray(sample_ids,dtype=np.int64))
        rows = np.searchsorted(self.ids,ids)
        if np.any(rows >= len(self.ids)) or not np.array_equal(self.ids[rows],ids):
            raise ValueError("Unknown supervision key")
        return self.targets[rows.tolist()] if len(rows) else self.targets.head(0)

    def cached(self, key, graph):
        # Full source axes permit reuse across different current run sets. Production
        # alignment still intersects exact IDs and applies the original presence masks.
        self.low = min(self.low,guard())
        return self.history.prepare(graph,restrict_runs=False)

    def prime(self, stopping=lambda: False):
        """Populate only context/training hour blocks, shared by all event windows."""
        start = perf_counter()
        last = max(t for (t,_),split in self.allowed.items() if split == "train")//60
        for hour in range(last+1):
            if stopping():
                break
            self.low = min(self.low,guard())
            self.loader._station_cache(hour)
        return perf_counter()-start

    def report(self):
        return dict(build=self.seconds, version=self.version, low_GiB=self.low/GIB,
                    peak_GiB=process_peak_rss()/GIB, nodes=self.nodes.cache_info()._asdict(),
                    station=self.loader._station_cache.cache_info()._asdict(),
                    index_MiB=sum(t.estimated_size() for t in [*self.tables.values(),self.targets])/2**20)


def prefetch(items, prepare):
    """One future only. Only the producer thread uses the store during iteration."""
    it = iter(items)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = next(it,None)
        if first is None:
            return
        future = pool.submit(prepare,first)
        for item in it:
            value = future.result()
            future = pool.submit(prepare,item)
            yield value
        yield future.result()
