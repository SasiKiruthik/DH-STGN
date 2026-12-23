"""Synthetic scoring checks, without loading supervised release rows."""
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scripts.score15d import crps,point,severe,weights


def test_visits_and_mape():
    w = weights([1,1,2])
    r = point(np.array([0.,0.,10.]),np.array([1.,3.,5.]),w)
    assert r['mae']==3.5 and r['mape_pct']==50 and np.isclose(r['rmse'],np.sqrt(15))


def test_decision_boundary():
    r,b = severe(np.array([0,0,1,1]),np.array([0.,.5,.5,1.]),np.ones(4))
    assert r['accuracy']==.75 and r['tp']==2 and r['fp']==1 and r['roc_auc']==.875
    assert r['brier']==.125 and r['ece']==0 and b[5,0]==2


def test_no_positive():
    r,_ = severe(np.zeros(2),np.array([0.,.1]),np.ones(2))
    assert r['pr_auc'] is None and r['precision'] is None and r['recall'] is None


def test_station_mixture():
    for y in [0.,.25,2.3]:
        def cdf(x):
            return .5+.5*ndtr(np.log(x)/.7)
        want = quad(lambda x:cdf(x)**2,0,y)[0]+quad(lambda x:(1-cdf(x))**2,y,np.inf)[0]
        assert abs(crps([y],[0],[0],[.7],False)[0]-want)<1e-8


def test_reported_crps():
    y = np.array([0,1,12,2000])
    k = np.arange(100000)
    ref = ((.5*ndtr((1-np.log(k+.5))/.8)-(k<y[:,None]))**2).sum(1)
    assert np.allclose(crps(y,[0]*4,[1]*4,[.8]*4,True),ref,atol=1e-5,rtol=0)
