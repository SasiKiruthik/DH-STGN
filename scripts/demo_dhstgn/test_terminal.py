"""Bounded terminal checks. Set DHSTGN_CAPTURE=1 to save the review transcript."""
import gc
import io
import json
import os
from contextlib import redirect_stdout
from unittest.mock import patch
import weakref

import numpy as np
import polars as pl
import pytest
import torch
from scripts.demo_dhstgn import __main__ as cli
from scripts.demo_dhstgn.engine import Demo, ROOT, sample_metrics
from src.data_preparation.preprocessing import process_peak_rss

OUT = ROOT/'reports/learning'


def test_sample_masks():
    p = dict(mean=2.,lower=0.,upper=3.)
    assert sample_metrics([(p,None)]) is None
    m = sample_metrics([(p,None),(p,0.),(p,5.)])
    assert m==dict(n=2,mae=2.5,rmse=np.sqrt(6.5),coverage=.5)


def test_menu_invalid():
    with patch('builtins.input',side_effect=['0','-1','11','bad','1']):
        assert cli.pick('test',['01025'])=='01025'
    with pytest.raises(cli.Cancel):
        cli.pick('none',[])


def compare(p,groups,seed):
    identity = p.request.graph.identity
    result = []
    for kind,rows in zip(['train','station'],groups):
        if not rows:
            continue
        path = ROOT/f'artifacts/results/task15d/test/{kind}{seed}.parquet'
        a = pl.scan_parquet(path).filter(pl.col('cutoff')==identity.cutoff_minute)
        a = a.filter(pl.col('family')==identity.family) if kind=='train' else a.filter(pl.col('view')=='actual')
        a = a.collect()
        errors = {}
        for x,y in rows:
            if kind=='train':
                hit = a.filter(pl.col('sample')==x['sample'])
            else:
                hit = a.filter((pl.col('hour')==x['hour'])&(pl.col('station')==x['station'])
                               &(pl.col('horizon')==x['step']))
            assert hit.height==int(y is not None)
            if y is None:
                continue
            ref = hit.row(0,named=True)
            assert ref['horizon']==x['step']
            np.testing.assert_allclose(y,ref['y'],atol=1e-6,rtol=1e-6)
            fields = ['mean','lower','upper']
            if kind=='train':
                assert bool(ref['timing_valid'])==(x['etd'] is not None)
                assert x['departure_delay']==x['mean']
                fields += ['prob','derived']
            for k in fields:
                atol = 1e-5 if k in ('prob','derived') else 1e-3
                np.testing.assert_allclose(x[k],ref[k],rtol=1e-5,atol=atol)
                errors[k]=max(errors.get(k,0),abs(x[k]-ref[k]))
        result.append(dict(kind=kind,issued=len(rows),metrics=sample_metrics(rows),max_abs=errors))
    return result


def test_session():
    # Different families, repeated cutoff, missing targets, negative reveal, model swaps.
    commands = iter(['0','7','5','01025','1','1','1',
        '1','bad','12301','2','1','9','Y','Y',
        '1','12301','2','2','6','Y','Y',
        '2','INVALID','CNB','18','Y','Y',
        '3','12301','2','9','Y','Y',
        '4','12301','2','2','6','Y','Y',
        '1','01025','1','1','1','Y','Y',
        '6','1','6','3','6','2',
        '2','CNB','18','Y','N','8'])
    records,refs,events = [],[],[]
    buf = io.StringIO()
    state = {'reveal':False,'forward':0}
    def respond(prompt):
        text = next(commands)
        print(prompt+text)
        state['reveal']=prompt.startswith('Reveal') and text=='Y'
        return text
    class Checked(Demo):
        def __init__(self):
            super().__init__()
            assert self.selected['seed']==123
            original = self.source.labels.retrieve
            def guarded(*args,**kwargs):
                assert state['reveal'] and records and records[-1]['fresh']
                events.append('labels')
                return original(*args,**kwargs)
            self.source.labels.retrieve = guarded

        def load(self,seed):
            super().load(seed)
            assert not self.model.training
            def hook(model,args):
                assert torch.is_inference_mode_enabled() and len(args)==3
                assert not any(hasattr(obj,'supervision') for obj in args)
                state['forward']+=1
                events.append('forward')
            self.model.register_forward_pre_hook(hook)

        def predict(self,r):
            before=state['forward']
            p = super().predict(r)
            assert state['forward']==before+1
            refs.append(weakref.ref(p))
            records.append(dict(seed=self.selected['seed'],device=str(self.device),fresh=True,
                family=r.graph.identity.family,minute=r.graph.identity.cutoff_minute,
                run=r.train[0]['run'] if r.train else None,times_s=r.times.copy(),
                peak_rss=process_peak_rss(),cuda_allocated=torch.cuda.memory_allocated()))
            return p

        def reveal(self,p):
            groups = super().reveal(p)
            records[-1]['comparison']=compare(p,groups,self.selected['seed'])
            return groups

    with redirect_stdout(buf),patch.object(cli,'Demo',Checked),patch('builtins.input',side_effect=respond):
        cli.main()
    gc.collect()
    assert not any(ref() for ref in refs)
    assert events==['forward','labels']*6+['forward']
    assert records[0]['run']=='12301/2024-09-26' and records[0]['minute']==37500
    assert records[1]['minute']==37488
    assert len(records[3]['comparison'])==2
    for rec in records[:5]:
        assert any(x['metrics'] for x in rec['comparison'])
    assert records[5]['comparison'][0]['metrics'] is None
    assert 'comparison' not in records[6]
    assert all(x in buf.getvalue() for x in ['Seed 42','Seed 2026','Seed 123','N/A','PI90','Directed edge'])
    if os.environ.get('DHSTGN_CAPTURE')=='1':
        (OUT/'task15h_transcript.txt').write_text(buf.getvalue(),encoding='utf8')
        (OUT/'task15h_measurements.json').write_text(json.dumps(records,indent=2),encoding='utf8')
