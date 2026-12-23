"""Train-only paired inference equivalence. No updates or validation traversal."""
import torch

from scripts.task14g import log
from src.learning.training.engine import Trainer
from src.learning.training.inputs import Inputs, H, E, ROOT, combine
from src.learning.training.store import Store


@torch.no_grad()
def outputs(model, samples):
    g,h,i,_ = combine(samples)
    histories = tuple(x.to("cuda") for x in h) if isinstance(h,tuple) else h.to("cuda")
    if len(samples)>1:
        from dataclasses import replace
        g = replace(g,supervision=None,queries=None)
    heads = model(g.to("cuda"),histories,i.to("cuda")).heads
    assert heads.departure.distribution is heads.arrival and not heads.departure.additional_dwell.any()
    return {**{f"{name}.{k}":v for name in ("arrival","station")
               for k,v in vars(getattr(heads,name)).items()},
            "departure":heads.departure.distribution.latent_moments().mean,
            "severe":heads.severe.probability,"tail":heads.severe.arrival_probability}


if __name__ == "__main__":
    source = Store()
    original = Inputs()
    t = Trainer(source)
    t.resume(ROOT/"artifacts/checkpoints/task14/pilot.pt")
    t.model.eval()
    for keys in ([(13800,H),(24268,E)],[(24300,H),(17220,H)]):
        baseline = [outputs(t.model,[original.get(k,{})]) for k in keys]
        samples = [source.get(k,{}) for k in keys]
        result = outputs(t.model,samples)
        differences = {}
        for name,v in result.items():
            expected = torch.cat([row[name] for row in baseline])
            differences[name] = (v-expected).abs().max().item()
            torch.testing.assert_close(v,expected,rtol=1e-4,atol=.001 if name=="departure" else 2e-5)
        log(dict(keys=keys,max_abs=differences))
