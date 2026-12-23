"""Isolated pre-14 probe. Run via python -B -m scripts.pre14_cuda after release verification.

Eval mode, epoch 8 coefficients only, no updates. Timings include synchronization.
Peak working set is cumulative. Missing schedule fields are inputs, not predictions.
"""
from copy import deepcopy
from dataclasses import fields, is_dataclass
from time import perf_counter
from types import SimpleNamespace
import gc

import torch
import yaml
from scripts import profile_multitask_objectives as p
from src.learning.data.batching import GraphSample, batch_samples
from src.learning.data.forecast_inputs import batch_issued_forecasts
from src.learning.models.delay_distributions import HurdleLogNormal

cuda = torch.cuda
MiB = 2**20


def stage(name, fn):
    cuda.synchronize()
    start = perf_counter()
    out = fn()
    cuda.synchronize()
    print(name, round(1000 * (perf_counter() - start), 3), 'ms')
    return out


def stress(device):
    raw = torch.tensor([[0., -2., -1.]] * 5, device=device, dtype=torch.double, requires_grad=True)
    dist = HurdleLogNormal.from_raw(raw)
    results = []
    for law, values in [(dist.reported_log_likelihood, [0, 1, 60, 10000, 1000000]),
                        (dist.station_log_likelihood, [0, .001, .5, 59.5, 10000.25])]:
        out = law(raw.new_tensor(values))
        grad, = torch.autograd.grad(out.sum(), raw, retain_graph=True)
        for x in (out, grad):
            assert x.dtype == torch.double and x.device.type == device and x.isfinite().all()
            results.append(x.detach().cpu().flatten())
    return torch.cat(results)


def devices(x):
    if torch.is_tensor(x):
        assert x.device == torch.device('cuda:0')
    elif is_dataclass(x):
        for f in fields(x):
            if f.name not in ('identity', 'identities', 'metadata', 'global_ids'):
                devices(getattr(x, f.name))
    elif isinstance(x, dict):
        for v in x.values():
            devices(v)
    elif isinstance(x, (tuple, list)):
        for v in x:
            devices(v)
    elif hasattr(x, 'to_dict'):
        devices(x.to_dict())


def predictions(h, obj):
    assert h.departure.distribution is h.arrival and not h.departure.additional_dwell.any()
    delay = h.arrival.latent_moments().mean.float()
    t = h.departure.candidate_timing(delay)
    assert torch.equal(t.departure_delay, delay) and not t.additional_dwell.any()
    keep = t.etd_valid
    assert torch.equal(t.candidate_etd[keep], (t.candidate_eta + t.actual_dwell)[keep])
    print('valid ETD', int(keep.sum()))
    values = dict(logit=h.severe.logit, severe=h.severe.probability, tail=h.severe.arrival_probability,
                  etd=t.candidate_etd, eta=t.candidate_eta, departure=t.departure_delay,
                  total=obj.total, **obj.normalized)
    for name in ('arrival', 'station'):
        for key, tensor in vars(getattr(h, name)).items():
            values[name + '.' + key] = tensor
    assert all(v.isfinite().all() for v in values.values())
    return {k: v.detach().cpu() for k, v in values.items()}


def probe(data, model, cpu, loss):
    g, history, issued, labels = data
    counts = p.SampledCutoffs(*(sum(i.family == f for i in issued.identities)
                                for f in ('hourly_joint', 'event_driven')))
    print('batch', counts, 'queries', len(issued.train), len(issued.station))
    with torch.no_grad():
        ref = cpu(g, history, issued)
        expected = predictions(ref.heads, loss(ref, labels, epoch=8, sampled=counts))
    model.zero_grad(set_to_none=True)
    gc.collect()
    cuda.empty_cache()
    cuda.reset_peak_memory_stats()
    print('free MiB', cuda.mem_get_info()[0]/MiB)
    def transfer():
        hist = tuple(v.to('cuda') for v in history) if isinstance(history, tuple) else history.to('cuda')
        return g.to('cuda'), hist, issued.to('cuda'), labels.to('cuda')
    inputs = stage('transfer', transfer)
    devices(inputs)
    pred = stage('forward', lambda: model(*inputs[:3]))
    devices(pred)
    obj = stage('objective', lambda: loss(pred, inputs[3], epoch=8, sampled=counts))
    devices(obj)
    got = predictions(pred.heads, obj)
    print('loss', {k: float(v.detach()) for k,v in obj.normalized.items()}, float(obj.total.detach()), obj.valid_counts)
    assert obj.total.dtype == torch.double
    if counts.hourly:
        assert obj.normalized['hierarchy'] > 0
    assert obj.normalized['severe_probability_consistency'] > 0
    stage('backward', obj.total.backward)
    groups = p.gradient_groups(model)
    temporal = model.encoder.spatial_temporal.temporal
    groups.update(temporal.regular.items())
    groups['event'] = temporal.event
    devices([v.grad for v in model.parameters()])
    norms = {k:p.gradient_norm(v.grad for v in m.parameters()) for k,m in groups.items()}
    print('norms', norms, 'all', p.gradient_norm(v.grad for v in model.parameters()))
    assert all(v > 0 for k,v in norms.items() if k != 'departure' and (counts.hourly or k != 'station'))
    peak = cuda.max_memory_reserved()
    print('MiB allocated reserved free_after peak_RSS',
          *(round(v/MiB, 2) for v in (cuda.max_memory_allocated(), peak, cuda.mem_get_info()[0], p.process_peak_rss())))
    print('max abs', {k:float((v-expected[k]).abs().max()) for k,v in got.items() if v.numel()})
    for k,v in got.items():
        # FP32 sparse reductions differ in order. Allow 0.001 min near zero on derived clocks.
        torch.testing.assert_close(v, expected[k], atol=1e-3 if k in ('eta','etd','departure') else 2e-5,
                                   rtol=1e-4, msg=lambda s: k+' '+s)
    return peak


def main():
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    design, train = [yaml.safe_load((p.ROOT/'configs'/f).read_text(encoding='utf8'))
                     for f in ('model_design.yaml','training_initial.yaml')]
    cpu = p.DHSTGN(p.FrozenContract.read(p.ROOT), design).eval()
    assert sum(v.numel() for v in cpu.parameters() if v.requires_grad) == 2171943
    assert not list(cpu.heads.departure.parameters())
    model = deepcopy(cpu).cuda()
    devices(list(model.parameters()) + list(model.buffers()))
    a, b = stress('cpu'), stress('cuda')
    print('FP64 max abs', (a-b).abs().max().item())
    torch.testing.assert_close(a,b,atol=1e-8,rtol=1e-8)
    inventory = stage('inventory', lambda: p.build_training_weights(p.ROOT,p.GRAPH_DIRECTORY))
    loss = p.MultitaskLoss(inventory, p.ObjectiveSettings.from_config(design,train))
    samples, peaks = [], []
    for minute in (11580,14821):
        print('cutoff',minute)
        result = stage('prepare', lambda: p.prepare(SimpleNamespace(cutoff=minute), inventory, design))
        print(result[4])
        samples.append(result[:4])
        peaks.append(max(probe(samples[-1],model,cpu,loss) for _ in range(3)))
    model.zero_grad(set_to_none=True)
    gc.collect()
    cuda.empty_cache()
    free = cuda.mem_get_info()[0]
    print('batch gate free / required MiB', free/MiB, sum(peaks)/MiB+2048)
    if free > sum(peaks)+2048*MiB:
        batch = stage('collate', lambda: batch_samples([GraphSample(g,i.train_queries,l) for g,h,i,l in samples]))
        forecasts = batch_issued_forecasts(batch, tuple(s[2] for s in samples))
        for _ in range(3):
            probe((batch,tuple(s[1] for s in samples),forecasts,batch.supervision),model,cpu,loss)
    print('PASS')


if __name__ == '__main__':
    main()
