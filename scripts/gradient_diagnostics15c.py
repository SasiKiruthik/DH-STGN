"""One-shot Task 15C probes. Run only within the authorized 48 graph budget."""
import hashlib
import json
import math
import random
from collections import defaultdict
from itertools import combinations

import numpy as np
import torch
from torch import nn

from scripts.gradient_audit15c import PINS
from src.learning.training.engine import Trainer
from scripts.validate_learning_environment import verify_frozen
from src.learning.training.inputs import ROOT, GRAPHS, DESIGN, TRAIN, H, E, Inputs, RELEASE
from src.learning.training.store import fingerprint
from src.learning.training.staging import stage, tensors, SampledCutoffs
from src.learning.models.dhstgn import DHSTGN
from src.learning.losses.training_weights import build_training_weights
from src.learning.losses.multitask_loss import MultitaskLoss, ObjectiveSettings
from src.validation.release import sha

OUT = ROOT/'reports/learning/task15c_gradient_diagnostics.json'
WORK = ROOT/'artifacts/results/gradient15c'
BASE = ROOT/'artifacts/checkpoints/production'
FILES = [BASE/f'seed{s}'/name for s in (42,123,2026) for name in ('best.pt','latest.pt')]
GROUPS = {1504:[19320,30410,28080,33071],2089:[25260,16918,20400,31893],3940:[14640,13301,24060,19101]}
TASKS = ['arrival','station','severe_classification','severe_probability_consistency','hierarchy']
ST = 'encoder.spatial_temporal.'
PROJ = ST+'spatial.input_representation.projections.'
K = ['train_node','station_node']


def verify():
    pins = [sha(p) for p in FILES]
    assert pins==PINS
    release = verify_frozen()
    assert release['freeze_sha256']==RELEASE
    fp = fingerprint()
    assert fp=='b088769ec9f9143ce3b756d53b4343d69d4201b31f9d85b9d46cf56d051d9a65'
    return dict(files=dict(zip([p.relative_to(ROOT).as_posix() for p in FILES],pins)),
                release=release,implementation=fp)


def seed_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def digest():
    return hashlib.sha256(torch.get_rng_state().numpy().tobytes()+
                          torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()


def features(micro,contract):
    result = {}
    for kind in K:
        spec = contract.nodes[kind]
        g = micro.graph.graph[kind]
        blocks = [('current',g.x,g.presence)]+[(name,b[kind].numeric,b[kind].presence)
                                                for name,b in micro.history.branches.items()]
        for name,x,mask in blocks:
            a = x[mask].numpy().astype(float)
            assert np.isfinite(a).all()
            entry = dict(present=len(a),slots=mask.numel())
            if len(a):
                entry.update(max_abs=np.abs(a).max(0).tolist(),mean=a.mean(0).tolist(),sd=a.std(0).tolist())
                mis = a[:,[spec.columns.index(k) for k in spec.missing]]
                assert np.isin(mis,[0,1]).all()
                entry['missing_rate'] = dict(zip(spec.missing,mis.mean(0).tolist()))
            result[kind+'.'+name] = entry
    return result


def hookset(model,record):
    hooks = []
    def capture(name):
        def save(module,args,out):
            record[name].append((args[:2] if name==ST+'fusion' else args[0],out))
        return save
    for name,m in model.named_modules():
        if (isinstance(m,nn.LayerNorm) or name.startswith(PROJ) or
            name in ('heads.arrival','heads.station','encoder.hierarchy',ST+'fusion',
                     ST+'temporal.event',ST+'temporal.fusion') or
            name.rpartition('.')[0] in (ST+'spatial.layers',ST+'temporal.regular')):
            hooks.append(m.register_forward_hook(capture(name)))
    return hooks


def leaves(x):
    if isinstance(x,torch.Tensor):
        if x.requires_grad:
            yield x
    elif isinstance(x,(list,tuple,dict)):
        for v in (x.values() if isinstance(x,dict) else x):
            yield from leaves(v)


def describe(x):
    x = x.detach().double()
    if not x.numel():
        return {}
    return dict(min=float(x.min()),max=float(x.max()),rms=float(x.square().mean().sqrt()))


def activation_report(record,grad,modules):
    report = {}
    for name,pairs in record.items():
        rows = []
        for x,y in pairs:
            a,b = list(leaves(x)),list(leaves(y))
            def stats(items):
                populated = [t for t in items if t.numel()]
                return dict(max_abs=max((float(t.detach().abs().max()) for t in populated),default=0.),
                            grad=math.sqrt(sum(float(grad[t].norm())**2 for t in populated if grad[t] is not None)))
            row = dict(input=stats(a),output=stats(b))
            if isinstance(modules[name],nn.LayerNorm) and x.numel():
                v = x.detach().float().var(-1,unbiased=False)
                row.update(var_min=float(v.min()),var_mean=float(v.mean()),var_median=float(v.median()),
                           below_eps=int((v<modules[name].eps).sum()),rows=v.numel())
                if grad[y] is not None:
                    active = grad[y].detach().abs().sum(-1)>0
                    if active.any():
                        row.update(active_min=float(v[active].min()),active_rows=int(active.sum()),
                                   active_below_eps=int((v[active]<modules[name].eps).sum()))
            if name.startswith(PROJ):
                row['shape'] = list(x.shape)
                row['column_max'] = x.detach().reshape(-1,x.size(-1)).abs().amax(0).tolist() if x.numel() else []
                if grad[x] is not None:
                    row['column_grad'] = grad[x].reshape(-1,x.size(-1)).norm(dim=0).tolist()
            rows.append(row)
        report[name] = rows
    return report


def likelihood(task,heads,aligned,record,grad,lossrows):
    dist = getattr(heads,task)
    x,raw = record['heads.'+task][0]
    targets = getattr(aligned,task)
    i,y = targets.prediction_rows,targets.targets
    if not len(y):
        return dict(n=0)
    assert len(i.unique())==len(i)
    y = y.double()
    params = [dist.zero_logit,dist.mu,dist.sigma]
    z,m,s = [t.detach()[i].double() for t in params]
    # Each eligible row uses a distinct head output. Linear weight gradient is an outer product.
    d = grad[raw][i].double()
    norm = d.norm(dim=1)
    head = norm*(1+x.detach()[i].double().square().sum(-1)).sqrt()
    scales = grad[lossrows].double()
    dd = torch.stack([grad[t][i].double() for t in params],1)
    valid = scales!=0
    deriv = dd[valid]/scales[valid,None]
    near = [(z.abs()>=11.76),((m-3.5).abs()>=5.39),((s<=.1635)|(s>=1.4865))]
    pos = y>0
    extreme = y>=180
    return dict(n=len(y),max_label=float(y.max()),zero=int((y==0).sum()),ge180=int(extreme.sum()),
                range=[describe(t) for t in (z,m,s)],near_bound=[int(t.sum()) for t in near],
                max_abs_standardized=float(((y[pos].log()-m[pos])/s[pos]).abs().max()) if pos.any() else None,
                max_abs_nll_derivative=deriv.abs().amax(0).tolist() if deriv.numel() else [],
                max_abs_scaled_derivative=dd.abs().amax(0).tolist(),
                extreme_raw_sq=float(norm[extreme].square().sum()),raw_sq=float(norm.square().sum()),
                individual=[dict(row=j,minutes=float(y[j]),nll=float(lossrows[j].detach()),
                                 head_l2=float(head[j]),raw_l2=float(norm[j]),scale=float(scales[j]),
                                 parameter_gradient=dd[j].tolist())
                            for j in sorted(set(extreme.nonzero().flatten().tolist()+[int(y.argmax()),int(head.argmax())]))])


def parameters(grads,params):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for g,p in zip(grads,params)]).double()


def group_metrics(vectors,model,coeff):
    total = vectors['total']
    weighted = {k:vectors[k]*coeff[k] for k in TASKS}
    error = float((sum(weighted.values())-total).norm()/total.norm())
    names = list(model.named_parameters())
    def summarize(v):
        modules = defaultdict(float)
        columns = {}
        for (name,p),part in zip(names,v.split([p.numel() for _,p in names])):
            modules[name.rsplit('.',1)[0]] += float(part.square().sum())
            if name.startswith(PROJ) and name.endswith('.weight'):
                columns[name] = part.view_as(p).norm(dim=0).tolist()
        return dict(norm=float(v.norm()),modules={k:math.sqrt(t) for k,t in modules.items()},columns=columns)
    def cosine(a,b):
        denom = a.norm()*b.norm()
        return float(a.dot(b)/denom) if denom>0 else None
    return dict(relative_error=error,total=summarize(total),
                tasks={k:dict(unweighted=float(vectors[k].norm()),weighted=summarize(v),
                              cosine_total=cosine(v,total)) for k,v in weighted.items()},
                cosines={a+' '+b:cosine(weighted[a],weighted[b]) for a,b in combinations(TASKS,2)})

def measure(model,loss,micro,contract,step,j,epoch,sums,counts):
    seed = 100000+10*step+j
    inputs = features(micro,contract)
    g = micro.graph.to('cuda')
    h = tensors(micro.history,lambda t:t.cuda())
    issued = micro.issued.to('cuda')
    aligned,cohorts,weights = tensors(micro.objective,lambda t:t.cuda())
    rec = defaultdict(list)
    hooks = hookset(model,rec)
    seed_rng(seed)
    before = digest()
    assert counts['forward']<48
    counts['forward']+=1
    with (WORK/'ledger.jsonl').open('a') as out:
        print(json.dumps(dict(**counts,step=step,position=j)),file=out)
    pred = model(g,h,issued)
    after = digest()
    for hook in hooks:
        hook.remove()
    heads = pred.heads
    rows = loss.observation_losses(heads,aligned)
    terms = loss.hierarchy_terms(*loss.hierarchy_moments(heads,cohorts))
    obj = loss.reduce(heads,rows,weights,terms,epoch,SampledCutoffs(2,2))
    Trainer.checked(pred,obj)
    report = dict(seed=seed,rng=[before,after],features=inputs,loss=float(obj.total.detach()),
                  terms={k:float(v.detach()) for k,v in obj.normalized.items()},norms={},likelihood={})
    params = list(model.parameters())
    for task in TASKS+['total']:
        extra = []
        if task in ('arrival','station'):
            dist = getattr(heads,task)
            row = rows[TASKS.index(task)]
            extra = [rec['heads.'+task][0][1],dist.zero_logit,dist.mu,dist.sigma,row]
        if task=='total':
            extra = list(dict.fromkeys(t for pairs in rec.values() for pair in pairs for t in leaves(pair)))
        extra = [t for t in extra if t.requires_grad]
        value = obj.total if task=='total' else obj.normalized[task]
        grads = torch.autograd.grad(value,params+extra,retain_graph=task!='total',allow_unused=True)
        counts['reverse']+=1
        v = parameters(grads[:len(params)],params)
        assert torch.isfinite(v).all()
        sums[task].add_(v)
        report['norms'][task] = float(v.norm())
        grad = dict(zip(extra,grads[len(params):]))
        if task=='total':
            report['activations'] = activation_report(rec,grad,dict(model.named_modules()))
        elif task in ('arrival','station'):
            report['likelihood'][task] = likelihood(task,heads,aligned,rec,grad,row)
    print(counts,step,j,report['norms']['total'],flush=True)
    return report


def run():
    if not __debug__ or OUT.exists() or WORK.exists():
        raise RuntimeError('Requires checks enabled and a fresh diagnostic directory')
    torch.set_num_threads(4)
    result = dict(before=verify(),counts=dict(forward=0,reverse=0,optimizer=0),evaluations=[],
                  groups=GROUPS,dropout=DESIGN['dropout'],mode='train',torch=str(torch.__version__))
    print('Verified',flush=True)
    source = Inputs()
    source.allowed = {k:s for k,s in source.allowed.items() if s=='train'}
    contract = source.adapter.contract
    result['columns'] = {k:list(contract.nodes[k].columns) for k in K}
    loss = MultitaskLoss(build_training_weights(ROOT,GRAPHS),ObjectiveSettings.from_config(DESIGN,TRAIN))
    result['coefficients'] = coeff = loss.settings.coefficients(8)
    history = {r['step']:r['keys'] for r in map(json.loads,(BASE/'seed2026/progress.jsonl').read_text().splitlines())
               if 'terms' in r}
    WORK.mkdir(parents=True,exist_ok=False)
    rng = {}
    try:
        for idx,epoch in [(0,20),(2,26),(4,14),(5,22)]:
            path = FILES[idx]
            state = torch.load(path,weights_only=True,map_location='cpu')
            assert state['validated']==epoch and loss.settings.coefficients(epoch)==coeff
            model = DHSTGN(contract,DESIGN).cuda().train()
            model.load_state_dict(state['model'],strict=True)
            del state
            assert sum(p.numel() for p in model.parameters() if p.requires_grad)==2171943
            for step,times in GROUPS.items():
                keys = list(zip(times,[H,E,H,E]))
                assert keys==list(map(tuple,history[step])) and all(source.allowed[k]=='train' for k in keys)
                batch = stage([source.get(k,{}) for k in keys],loss,1)
                sums = {k:torch.zeros(2171943,dtype=torch.float64,device='cuda') for k in TASKS+['total']}
                graphs = []
                for j,micro in enumerate(batch):
                    graph = measure(model,loss,micro,contract,step,j,epoch,sums,result['counts'])
                    assert rng.setdefault((step,j),graph['rng'])==graph['rng']
                    graphs.append(graph)
                metrics = group_metrics(sums,model,coeff)
                metrics['within_1e_3'] = metrics['relative_error']<1e-3
                data = dict(state=path.parent.name+'/'+path.name,epoch=epoch,step=step,graphs=graphs,**metrics)
                result['evaluations'].append(data)
                (WORK/f'{idx}_{step}.json').write_text(json.dumps(data,allow_nan=False))
                print(data['state'],step,metrics['total']['norm'],metrics['relative_error'],flush=True)
                del batch,sums
            del model
        assert result['counts']==dict(forward=48,reverse=288,optimizer=0)
    finally:
        result['after'] = verify()
        assert result['after']==result['before']
        (WORK/'verification.json').write_text(json.dumps({k:v for k,v in result.items() if k!='evaluations'}))
    result['peak_cuda_bytes'] = torch.cuda.max_memory_allocated()
    payload = json.dumps(result,allow_nan=False)
    with OUT.open('x',encoding='utf8') as out:
        out.write(payload)


if __name__=='__main__':
    run()
