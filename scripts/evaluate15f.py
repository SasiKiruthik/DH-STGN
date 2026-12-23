"""Evaluate only after all 15 terminal states pass verification. Reuse the locked evaluator."""
import json
from unittest.mock import patch
import torch
from scripts import evaluate_dhstgn as ev
from scripts.ablate15f import OUT, MODES, SEEDS, configure, verify, check_locked, sha, save, ROOT, STEPS


def read(path):
    return json.loads(path.read_text())


def audit():
    pilot = read(OUT/'pilot.json')
    assert pilot['record']['code']==sha(ROOT/'scripts/ablate15f.py')
    assert pilot['record']['locked']==check_locked()
    assert pilot['record']['verified']==json.loads(json.dumps(verify()))
    runs = {}
    for v in MODES:
        for s in SEEDS:
            path = OUT/v/str(s)
            info = read(path/'complete.json')
            assert info['epochs']==50 or info['stale']==8
            assert info['selected']==info['epochs']-info['stale']
            for key,n in [('best','selected'),('latest','epochs')]:
                file = path/(key+'.pt')
                assert sha(file)==info['pins'][key]
                state = torch.load(file,weights_only=True,map_location='cpu')
                assert state['signature'][1]==s
                assert state['signature'][-5:]==('15F',v,pilot['pilots'][v]['params'],MODES[v],pilot['record']['code'])
                assert state['step']==state['validated']*STEPS==info[n]*STEPS
                assert state['best']==info['score']
            runs[v+str(s)] = info
    return runs


def main():
    runs = audit()
    for v in MODES:
        directory = OUT/v/'test'
        files = [OUT/v/str(s)/k for s in SEEDS for k in ('best.pt','latest.pt')]
        if (directory/'complete.json').exists():
            assert read(directory/'complete.json')==[runs[v+str(s)]['pins'] for s in SEEDS]
            continue
        directory.mkdir(exist_ok=False)

        def models(source):
            result = {}
            for s,file in zip(SEEDS,files[::2]):
                net = ev.DHSTGN(source.adapter.contract,ev.DESIGN)
                assert configure(net,v)==read(OUT/'pilot.json')['pilots'][v]['params']
                net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['model'],strict=True)
                result[s] = net.cuda().eval()
            return result

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        # Three models share each prepared graph as in 15D. All output paths are isolated.
        with patch.object(ev,'load_models',models),patch.object(ev,'FILES',files):
            ev.execute('test',directory)
        assert read(directory/'run.json')['graphs']==6832
        save(directory/'complete.json',[runs[v+str(s)]['pins'] for s in SEEDS])
    assert audit()==runs


if __name__=='__main__':
    assert __debug__
    main()
