"""Offline reduction of fixed diagnostics and four weight dictionaries. No model execution."""
import json
import math
from statistics import median
import torch
from src.learning.data.input_validation import EDGE_WIDTHS
from scripts.gradient_diagnostics15c import OUT, BASE, ST, PROJ, K, sha


def summarize(rows, pins):
    state = rows[0]['state']
    path = BASE/state
    assert pins['artifacts/checkpoints/production/'+state]==sha(path)
    weights = torch.load(path,map_location='cpu',weights_only=True)['model']
    graphs = [g for r in rows for g in r['graphs']]
    summary = {}
    for layer in (0,1):
        prefix = ST+'spatial.layers.'+str(layer)
        scores = {}
        for _,name,target in EDGE_WIDTHS:
            q = weights[prefix+'.queries.'+target+'.weight'].double().view(4,32,128)
            k = weights[prefix+'.keys.'+name+'.weight'].double().view(4,32,128)
            scores[name] = torch.linalg.matrix_norm(q.transpose(1,2)@k/math.sqrt(32),ord=2).tolist()
        def boundary(g,field):
            return g['activations'][prefix][0][field]['grad']
        residual = [math.hypot(*(g['activations'][prefix+'.attention_norm.'+kind][0]['input']['grad']
                                 for kind in K)) for g in graphs]
        summary[prefix] = dict(score_operator_norm=scores,
            median_input=median(boundary(g,'input') for g in graphs),
            median_output=median(boundary(g,'output') for g in graphs),
            median_residual=median(residual),
            input_over_attention_residual=[boundary(g,'input')/v for g,v in zip(graphs,residual)])
    for task in ('arrival','station'):
        items = [g['likelihood'][task] for g in graphs if g['likelihood'][task]['n']]
        indiv = [x for t in items for x in t['individual']]
        summary[task] = dict(n=sum(t['n'] for t in items),ge180=sum(t['ge180'] for t in items),
            max_label=max(t['max_label'] for t in items),
            near_bound=[sum(t['near_bound'][i] for t in items) for i in range(3)],
            max_abs_derivative=[max(t['max_abs_nll_derivative'][i] for t in items) for i in range(3)],
            extreme_share=sum(t['extreme_raw_sq'] for t in items)/sum(t['raw_sq'] for t in items),
            largest_head=max(indiv,key=lambda x:x['head_l2']),
            largest_extreme_head=max((x for x in indiv if x['minutes']>=180),key=lambda x:x['head_l2']))
    for r in rows:
        mods = r['total']['modules']
        summary[r['step']] = dict(module_norms={p:math.sqrt(sum(v*v for k,v in mods.items() if k.startswith(p)))
            for p in [PROJ+kind for kind in K]+[ST+'spatial.layers',ST+'temporal.regular',ST+'temporal.event',
                                                ST+'fusion','encoder.hierarchy','queries','heads']})
    return summary


if __name__=='__main__':
    torch.set_num_threads(4)
    d = json.loads(OUT.read_text())
    assert d['before']==d['after'] and len(d['evaluations'])==12
    runs = d['evaluations']
    assert all(r['within_1e_3'] for r in runs)
    for r in runs:
        ref = next(t for t in runs if t['step']==r['step'])
        for g,b in zip(r['graphs'],ref['graphs'],strict=True):
            assert g['rng']==b['rng'] and g['features']==b['features']
    d['summary'] = {runs[i]['state']:summarize(runs[i:i+3],d['before']['files']) for i in range(0,12,3)}
    for name,s in d['summary'].items():
        print(name)
        for k,x in s.items():
            if 'score_operator_norm' in x:
                print(k, max((max(v),n) for n,v in x['score_operator_norm'].items()),
                      median(x['input_over_attention_residual']))
    OUT.write_text(json.dumps(d,allow_nan=False),encoding='utf8')
