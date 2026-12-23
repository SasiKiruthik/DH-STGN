"""Sequential, resumable Task 15E production. --pilot validates training and selection only."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from scripts.baselines15e import Station,Trains,MODELS,OUT,SEEDS,RSTGCN,Mixture,H,E,GraphLoader,GRAPHS,ROOT
from src.learning.training.engine import atomic_save,rate,plan,rng,restore_rng,TRAIN,sha
from src.learning.training.store import guard,process_peak_rss

clock = time.perf_counter


def model(data):
    return (RSTGCN(data.n) if isinstance(data,Station) else Mixture(data.n,data.features)).cuda()


def groups(data,keys,seed,epoch):
    if isinstance(data,Station):
        k = keys.copy()
        import random
        random.Random(f'{seed}:hour:{epoch}').shuffle(k)
        return [k[j:j+4] for j in range(0,len(k),4)]
    return plan({f:[t for t,g in keys if g==f] for f in (H,E)},seed,epoch)


def objective(net,data,group):
    net.train()
    net.zero_grad(set_to_none=True)
    total = 0.
    for key in group:
        x,idx,y,w = data.sample(key)
        delta = net(*x)[idx]-y
        loss = ((delta.square() if isinstance(data,Station) else delta.abs())*w).sum()/len(group)
        loss.backward()
        total = total+loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    assert torch.isfinite(total)
    return float(total),float(norm)


def merge(samples):
    rows = []
    offset,n = 0,0
    for (x,edge,age,query,lead),idx,_,_ in samples:
        q = query.clone()
        q[:,0]+=offset
        rows.append((x,edge+offset,age,q,lead,idx+n))
        offset+=len(x)
        n+=len(q)
    parts = [torch.cat(z,dim=int(j==1)) for j,z in enumerate(zip(*rows))]
    return parts[:-1],parts[-1]


@torch.no_grad()
def evaluate(net,data,keys,split,save=None):
    net.eval()
    start = clock()
    scores,times = {},[]
    for f in ([H] if isinstance(data,Station) else [H,E]):
        rows = data.tables[split,f]
        order = sorted(k for k in keys if k[1]==f)
        values = []
        batch = 1 if save or isinstance(data,Station) else 4
        for j in range(0,len(order),batch):
            if torch.cuda.memory_reserved()>4*2**30:
                torch.cuda.empty_cache()
            if save:
                torch.cuda.synchronize()
                t0 = clock()
            samples = [data.sample(k) for k in order[j:j+batch]]
            if len(samples)>1:
                x,idx = merge(samples)
            else:
                x,idx = samples[0][:2]
            if save:
                torch.cuda.synchronize()
                t1 = clock()
            out = net(*x)
            if save:
                torch.cuda.synchronize()
                t2 = clock()
            values.append(out[idx]*60)
            if save:
                times.append([order[j][0],f,t1-t0,t2-t1])
        p = torch.cat(values).cpu().numpy()
        assert np.isfinite(p).all() and len(p)==len(rows)
        ae = abs(p.astype(float)-rows['y'].to_numpy())
        if isinstance(data,Station):
            scores.update({str(h):float(ae[rows['horizon'].to_numpy()==h].mean()) for h in (1,2,3)})
        else:
            _,i,n = np.unique(rows['visit'].to_numpy(),return_inverse=True,return_counts=True)
            scores[f] = float((np.bincount(i,weights=ae)/n).mean())
        if save:
            import polars as pl
            cols = ['station','hour','horizon','y'] if isinstance(data,Station) else ['sample','visit','run','horizon','y']
            rows.select(cols).with_columns(pl.Series('prediction',p)).write_parquet(save/(f+'.parquet'))
    assert np.isfinite(list(scores.values())).all()
    return dict(components=scores,score=float(np.mean(list(scores.values()))),seconds=clock()-start,timing=times)


def profile(data,train,val,folder):
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    net = model(data)
    batches = groups(data,train,42,1)
    losses = []
    sync = torch.cuda.synchronize
    sync()
    t = clock()
    for g in batches[:4]:
        losses.append(objective(net,data,g))
    sync()
    seconds = clock()-t
    info = evaluate(net,data,val,'validation')
    path = folder/'pilot.pt'
    atomic_save(dict(model=net.state_dict(),score=info['score']),path)
    state = torch.load(path,weights_only=True,map_location='cpu')
    net.load_state_dict(state['model'])
    assert state['score']==info['score']
    if isinstance(data,Trains):
        with torch.no_grad():
            pair = [data.sample(k) for k in val[:2]]
            x,idx = merge(pair)
            torch.testing.assert_close(net(*x)[idx],torch.cat([net(*v[0])[v[1]] for v in pair]),rtol=1e-4,atol=1e-5)
    stats = dict(steps=len(batches),train_graphs_s=16/seconds,parameters=sum(p.numel() for p in net.parameters()),
        allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),ram=process_peak_rss(),
        validation=info,loss_norm=losses,epoch_estimate_s=seconds*len(batches)/4+info['seconds'],
        checkpoint=sha(path),gpu=torch.cuda.get_device_name())
    (folder/'pilot.json').write_text(json.dumps(stats,indent=2))
    print(folder.name,stats,flush=True)


def fit(data,train,val,folder,seed):
    folder.mkdir(exist_ok=True)
    latest,best = folder/'latest.pt',folder/'best.pt'
    torch.manual_seed(seed)
    net = model(data)
    cfg = TRAIN['optimizer']
    opt = torch.optim.AdamW(net.parameters(),lr=cfg['learning_rate'],betas=tuple(cfg['betas']),
                           weight_decay=cfg['weight_decay'],eps=cfg['epsilon'])
    rows = []
    low,stale = float('inf'),0
    if latest.exists():
        old = torch.load(latest,weights_only=True,map_location='cpu')
        assert old['seed']==seed
        net.load_state_dict(old['model'])
        opt.load_state_dict(old['optimizer'])
        restore_rng(old['rng'])
        rows,low,stale = old['rows'],old['best'],old['stale']
    while len(rows)<50 and stale<8:
        guard()
        epoch = len(rows)+1
        batches = groups(data,train,seed,epoch)
        torch.cuda.reset_peak_memory_stats()
        t = clock()
        losses = []
        for i,b in enumerate(batches,1):
            if torch.cuda.memory_reserved()>4*2**30:
                torch.cuda.empty_cache()
            opt.param_groups[0]['lr'] = rate((epoch-1)*193+round(i*193/len(batches)))
            losses.append(objective(net,data,b))
            opt.step()
        torch.cuda.synchronize()
        secs = clock()-t
        metrics = evaluate(net,data,val,'validation')
        improved = metrics['score']<low
        if improved:
            low,stale = metrics['score'],0
        else:
            stale+=1
        row = dict(epoch=epoch,train_s=secs,validation=metrics,low=low,stale=stale,
            updates=losses,loss=float(np.mean(losses,0)[0]),lr=opt.param_groups[0]['lr'],
            allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),rss=process_peak_rss())
        rows.append(row)
        state = dict(model=net.state_dict(),optimizer=opt.state_dict(),rng=rng(),rows=rows,seed=seed,best=low,stale=stale)
        if improved:
            atomic_save(state,best)
        atomic_save(state,latest)
        (folder/'epochs.json').write_text(json.dumps(rows,allow_nan=False))
        print(folder.parent.name,seed,epoch,round(metrics['score'],5),stale,round(secs+metrics['seconds'],1),flush=True)
    checkpoint = torch.load(best,weights_only=True,map_location='cpu')
    assert checkpoint['best']==min(x['validation']['score'] for x in rows)==low
    assert len(checkpoint['rows'])==1+int(np.argmin([x['validation']['score'] for x in rows]))
    return len(checkpoint['rows'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=['pilot','fit','test'])
    parser.add_argument('name',choices=MODELS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    folder = OUT/args.name
    folder.mkdir(exist_ok=True,parents=True)
    start = clock()
    data = (Station if args.name==MODELS[0] else Trains)(GraphLoader(GRAPHS,ROOT))
    if args.phase=='test':
        test = data.prepare('test')
        print('test ready',len(test),flush=True)
        for s in SEEDS:
            run = folder/str(s)
            net = model(data)
            saved = torch.load(run/'best.pt',map_location='cpu',weights_only=True)
            net.load_state_dict(saved['model'])
            torch.cuda.reset_peak_memory_stats()
            if isinstance(data,Trains):
                data.packed.cache_clear()
            result = evaluate(net,data,test,'test',run)
            result.update(epoch=len(saved['rows']),best=sha(run/'best.pt'),latest=sha(run/'latest.pt'),
                          allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
            (run/'inference.json').write_text(json.dumps(result))
            print(s,result['components'],flush=True)
            del net
    else:
        train = data.prepare('train')
        val = data.prepare('validation')
        print('ready',len(train),len(val),clock()-start,flush=True)
        if args.phase=='pilot':
            profile(data,train,val,folder)
        else:
            assert (folder/'pilot.json').exists()
            for s in SEEDS:
                fit(data,train,val,folder/str(s),s)
    print('elapsed',clock()-start)


if __name__=='__main__':
    assert __debug__
    main()
