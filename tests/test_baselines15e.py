import numpy as np
import pandas as pd
import torch
from scripts.baselines15e import RSTGCN,Mixture,normalized
from scripts.statistical15e import completed_grid,lookup
from scripts.train15e import merge


def test_cutoff():
    a = completed_grid((np.array([0,2]),np.array([0,0]),np.array([5,12])),2,4)
    assert np.isnan(a[0,0]) and np.isnan(a[:,1]).all()
    assert a[1:,0].tolist()==[5,5,12,12]


def test_priors_and_fitting():
    d = pd.DataFrame(dict(station=[0]*5+[1]*4,y=np.arange(9)))
    assert lookup(d,['station'])=={0:2}
    x = normalized(np.array([[1.],[3.],[101.],[np.nan]]),[True,True,False,False])
    np.testing.assert_allclose(x,[[-1,0],[1,0],[99,0],[0,1]])


def test_station():
    net = RSTGCN(5)
    edges = torch.tensor([[0,1,2],[1,0,1]])
    y = net(torch.randn(5,5,10),edges,torch.tensor([0.,.5,1.]))
    assert y.shape==(15,) and (y>=0).all()
    y.sum().backward()
    assert all(t.grad is not None and t.grad.isfinite().all() for t in net.parameters())


def test_disjoint_sequences():
    net = Mixture(6,4).eval()
    a = (torch.randn(3,8,4),torch.tensor([[0,1],[1,0]]),torch.randn(3,2),
         torch.tensor([[0,1,0],[0,1,1],[2,3,2]]),torch.randn(3,2))
    group = [(a,torch.tensor([0,2]),None,None)]*2
    x,idx = merge(group)
    torch.testing.assert_close(net(*x)[idx],net(*a)[[0,2]].repeat(2),atol=1e-6,rtol=1e-5)
