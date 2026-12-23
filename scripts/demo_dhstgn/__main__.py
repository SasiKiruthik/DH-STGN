"""Run with python -m scripts.demo_dhstgn from the repository root."""
import json
from datetime import timedelta
import warnings

warnings.filterwarnings('ignore',message='.*torch.jit.script.*deprecated.*',category=FutureWarning)
import polars as pl
import torch
from .engine import Demo, H, E, ROOT, sample_metrics

LINE = '='*60
MENU = """
1. Train-level delay prediction
2. Station-level delay prediction
3. Joint train and station prediction
4. Severe-delay prediction
5. Inspect graph and temporal input information
6. Change model checkpoint
7. View overall scientific performance
8. Exit"""
CAVEATS = """Retrospective held-out test • September 2024 RSTGCN
Unseen during training, already evaluated scientifically.
Historical event availability and absolute clocks are unverified.
Unified dwell adds zero extra dwell. Independent physical departure
accuracy is unverified. ETA and ETD are candidate clocks only.
These data do not establish live deployment accuracy."""


class Cancel(Exception):
    pass


def ask(prompt):
    value = input(prompt).strip()
    if value=='q':
        raise Cancel
    return value


def pick(title,items,labels=None):
    if not items:
        print('No issued choices here. Try another selection.')
        raise Cancel
    page = 0
    while True:
        print(title)
        for i in range(page,min(page+10,len(items))):
            print(f' {i+1:>4}  {(labels or items)[i]}')
        x = ask(f'Number 1–{len(items)}'+('  [n/p pages]' if len(items)>10 else '')+'  [q back]: ')
        if x.isascii() and x.isdecimal() and len(x)<8 and 0<int(x)<=len(items):
            return items[int(x)-1]
        if x=='n' and page+10<len(items):
            page+=10
        elif x=='p' and page:
            page-=10
        else:
            print('Unavailable selection.')


def identifier(title,values):
    while True:
        x = ask(title+'  [Enter browse, q back]: ').upper()
        if not x:
            return pick(title,sorted(values))
        if x in values:
            return x
        print('Unknown or unavailable identifier. Preserve leading zeros.')


def select(d,mode):
    if mode=='2':
        code = identifier('Station code',d.codes)
        times = d.hours.group_by('cutoff_hour','prediction_cutoff').len().sort('cutoff_hour').rows()
        t = pick('Hourly cutoff', [h*60 for h,_,_ in times],
                 [f'{dt:%Y-%m-%d %H:%M}  H1–H{n}' for _,dt,n in times])
        return d.prepare(H,t,code=code)
    a = d.catalog
    if mode=='3':
        a = a.filter(pl.col('family')==H)
    number = identifier('Train number',set(a['train_number'].unique()))
    a = a.filter(pl.col('train_number')==number)
    run = pick('Candidate journey / date',sorted(a['candidate_run_id'].unique()))
    a = a.filter(pl.col('candidate_run_id')==run)
    family = H if mode=='3' else pick('Prediction family',[f for f in (H,E) if f in a['family']])
    times = (a.filter(pl.col('family')==family).sort('cutoff_minute','station_step')
             .group_by('cutoff_minute','prediction_cutoff',maintain_order=True)
             .agg('target_station_code').rows())
    t = pick('Cutoff and scheduled visits',[v for v,_,_ in times],
             [f'{dt:%Y-%m-%d %H:%M}  {" → ".join(codes)}' for _,dt,codes in times])
    return d.prepare(family,t,run,joint=mode=='3')


def clock(r,minutes):
    if minutes is None:
        return 'N/A'
    return (r.graph.identity.cutoff+timedelta(seconds=round(minutes*60))).strftime('%m-%d %H:%M:%S')


def inputs(r):
    info = r.graph.identity
    print(f'\n{info.family}  |  {info.cutoff}  |  cutoff {info.cutoff_minute}  |  test')
    if r.train:
        first = r.train[0]
        print(f"Train {first['run'].split('/')[0]}   Journey {first['run']}")
        print(f"Latest observed station {first['last']}   Reported delay {first['delay']} min")
        print('Visit  Code    Schedule row   Scheduled arrival   Scheduled departure')
        for a in r.train:
            print(f"{a['step']:>5}  {a['code']:<7} {a['occurrence']:>12}   {clock(r,a['arrival']):<19} {clock(r,a['departure'])}")
        if len(r.train)<3:
            print('Unissued scheduled visits are N/A.')
    elif r.stations:
        print('Station',r.stations[0]['code'])


def inspect_graph(r):
    g = r.graph.graph
    for k in g.node_types:
        print(k,'nodes',g[k].num_nodes,'numerical tensor',tuple(g[k].x.shape),
              'present',int(g[k].presence.sum()))
    print('Directed edge instances',g.num_edges)
    for rel in g.edge_types:
        b = g[rel]
        print(f'  {rel[1]:<26} {b.num_edges:>7}   edge_attr {tuple(b.edge_attr.shape)}')
        if rel[0]=='train_node' and r.train:
            local = int(r.issued.train['run_local_index'][r.train[0]['index']])
            dest = b.edge_index[1,b.edge_index[0]==local][:5].tolist()
            if dest:
                print('    Outgoing examples:',', '.join(r.graph.identity.identities[rel[2]][j] for j in dest))
    for branch,blocks in r.history.branches.items():
        print(branch,'offsets in minutes',r.history.offsets[branch].tolist())
        for node,b in blocks.items():
            print(' ',node,tuple(b.numeric.shape),'present',int(b.presence.sum()),'/',b.presence.numel())
    print('Issued queries   Train',len(r.issued.train),'  Station',len(r.issued.station))


def forecast(p):
    r = p.request
    if p.train:
        print('\nScheduled visits · delay in minutes · central 90% interval')
        print('Code   Visit   Scheduled arr.    Arr.    Dep.  Candidate ETA   Candidate ETD     PI90      Severe')
        for a in p.train:
            print(f"{a['code']:<6} {a['step']:>4}  {clock(r,a['arrival']):<15} {a['mean']:>6.2f}  "
                  f"{a['departure_delay']:>6.2f}  {clock(r,a['eta']):<15} {clock(r,a['etd']):<15} "
                  f"[{a['lower']:.0f}, {a['upper']:.0f}]  {a['prob']:.2%}")
        print('\nSevere = reported arrival delay ≥ 60 min. Direct score cutoff 0.5.')
        print('Code   Visit     Direct    Distribution-derived   Direct class')
        for a in p.train:
            print(f"{a['code']:<6} {a['step']:>4}   {a['prob']:>8.3%}   {a['derived']:>19.3%}   "
                  f"{'Severe' if a['prob']>=.5 else 'Below threshold'}")
    if p.stations:
        print('\nStation-hour mean arrival delay (min) · hour horizons differ from visit steps')
        print('Code   Horizon  Half-open interval                Mean    Central 90% interval')
        for a in p.stations:
            h = a['step']
            print(f"{a['code']:<7} H{h}    [{clock(r,60*(h-1))}, {clock(r,60*h)})  "
                  f"{a['mean']:>6.2f}   [{a['lower']:.2f}, {a['upper']:.2f}]")
        if len(p.stations)<3*len({a['code'] for a in p.stations}):
            print('Unissued horizons at the split boundary are N/A.')
    print('\nMeasured ms (excludes prompts and outcome lookup)')
    print('  '.join(f'{k} {1000*v:.1f}' for k,v in r.times.items()))


def validation(groups):
    for name,rows in zip(['Scheduled visit','Station hour'],groups):
        if not rows:
            continue
        print('\n'+name+' · sample validation only, minutes · signed = predicted − reported')
        print('Code    Step   Predicted   Reported    Signed   Absolute   In PI90'+
              ('   Reported severe' if name=='Scheduled visit' else ''))
        for a,y in rows:
            txt = f"{a['code']:<7} {a['step']:>4}   {a['mean']:>9.2f}"
            if y is None:
                print(txt+'        N/A   (unavailable or ineligible)')
                continue
            e = a['mean']-y
            severe = ('Yes' if y>=60 else 'No') if name=='Scheduled visit' else ''
            print(f"{txt}  {y:>9.2f} {e:>9.2f}  {abs(e):>9.2f}   "
                  f"{'Yes' if a['lower']<=y<=a['upper'] else 'No':<9} {severe}")
        m = sample_metrics(rows)
        print(f"Valid {m['n']}/{len(rows)}   MAE {m['mae']:.3f}   RMSE {m['rmse']:.3f}   "
              f"PI90 coverage {m['coverage']:.1%}" if m else 'Valid 0 · sample metrics N/A')


def benchmark():
    records = json.loads((ROOT/'reports/learning/task15g_final_scientific_report.json').read_text(encoding='utf8'))
    x = {(a['model'],a['task'],a['metric']):a for a in records['results']}
    print('\nArchived Task 15G · three-seed benchmark, separate from this sample')
    print('Task                 MAE ± sample SD (min)   PI90 coverage    F1     PR-AUC')
    for name,k in [('Hourly','arrival/hourly_joint/visit'),('Event','arrival/event_driven/visit'),
                   ('Event next stop','arrival/event_driven/visit/horizon/1'),
                   *[(f'Station H{h}',f'station/actual/H{h}') for h in (1,2,3)]]:
        a = x['A0',k,'mean_mae']
        severe = k.replace('arrival','severe')+'/prob'
        extra = '  '.join(f"{x['A0',severe,m]['mean']:.4f}" for m in ('f1','pr_auc')) if ('A0',severe,'f1') in x else ''
        print(f"{name:<19} {a['mean']:>7.4f} ± {a['sample_sd']:.4f}          {x['A0',k,'covered']['mean']:.2%}      {extra}")
    print(f"Composite MAE {x['A0','composite','mae']['mean']:.6f} min")
    print('MAE reduction vs adapted research baselines')
    for (model,k,m),a in x.items():
        if model in ('RSTGCN','GAT-LSTM-GRU-MoE') and m=='mean_mae' and '/horizon/' not in k:
            print(f"  {model:<18} {k:<30} {a['relative_pct']:+.2f}%")
    print('Composite MAE change vs A0 (positive means worse)')
    for v,label in zip(['A1','A3','A8','A9','A10'],['No edge conditioning','Ordinary TCN',
             'No hierarchical exchanges','No consistency penalty','Fixed-scale mean consistency']):
        print(f"  {v:<4} {label:<32} {x[v,'composite','mae']['relative_pct']:+.2f}%")
    print('A3 improved all three seeds. Gating superiority is unproven. A0 stays fixed.')
    print('A10 selected two states before regularization began. Attribution is limited.')


def main():
    print(LINE,'DH-STGN PREDICTION SYSTEM'.center(60),LINE,CAVEATS,sep='\n')
    print('Verifying A0 and loading validation-selected checkpoint…')
    d = Demo()
    device = torch.cuda.get_device_name(d.device) if d.device.type=='cuda' else 'CPU'
    while True:
        s = d.selected
        print('\n'+LINE)
        print(f"A0 · {d.info['dataset']['release']} · {device} · 2,171,943 parameters")
        print(f"Seed {s['seed']} · epoch {s['epoch']} · validation MAE {s['best_validation_mae_min']:.6f} min")
        print('SHA-256 verified · strict load OK · retrospective test · q backs out')
        print(MENU)
        try:
            choice = input('Enter your choice: ').strip()
            if choice=='8':
                return
            if choice=='7':
                benchmark()
            elif choice=='6':
                seed = pick('Validation-selected checkpoints',list(d.choices),
                            [f"Seed {k} · epoch {v['epoch']} · validation MAE {v['best_validation_mae_min']:.6f}"
                             for k,v in d.choices.items()])
                d.load(seed)
            elif choice in ('1','2','3','4','5'):
                r = select(d,choice)
                inputs(r)
                if choice=='5':
                    inspect_graph(r)
                    continue
                if not r.train and not r.stations:
                    print('No issued targets for this station at this cutoff.')
                    continue
                if ask('Run fresh inference? [Y/N]: ').lower()!='y':
                    continue
                p = d.predict(r)
                forecast(p)
                if ask('Reveal actual reported outcomes and validate predictions? [Y/N]: ').lower()=='y':
                    validation(d.reveal(p))
                del p
            else:
                print('Choose 1 through 8.')
        except Cancel:
            continue
        except (KeyboardInterrupt,EOFError):
            print('\nSession closed.')
            return


if __name__=='__main__':
    main()
