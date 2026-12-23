"""Fixed scoring primitives for the Task 15D protocol."""
import numpy as np
from scipy.special import ndtr, expit, ndtri


def crps(y,logit,mu,sigma,discrete,tol=1e-5):
    """Exact station mixture. Train CDF sum with a per-row upper bound on omitted squared survival."""
    y,a,m,s = [np.asarray(x,dtype=float) for x in (y,logit,mu,sigma)]
    assert np.isfinite([y,a,m,s]).all() and (s>0).all() and (y>=0).all()
    p,q = expit(a),expit(-a)
    e = np.exp(m+s*s/2)
    if not discrete:
        z = (np.log(np.where(y>0,y,1))-m)/s
        z[y==0] = -np.inf
        return y*(2*(p+q*ndtr(z))-1)+q*e*(1-2*ndtr(z-s))-p*q*e-q*q*e*(2*ndtr(s/np.sqrt(2))-1)
    assert (y==np.floor(y)).all()
    # For k >= K >= y, sum S(k)^2 <= S(K) E[Y] <= S(K) q (E[X|positive]+0.5).
    limit = np.maximum(y,np.ceil(np.exp(m-s*ndtri(np.minimum(.5,tol/(q*q*(e+.5))))))).astype('int64')
    out = np.zeros(len(y))
    for power in np.unique(np.ceil(np.log2(limit)).astype(int)):
        ids = np.flatnonzero(np.ceil(np.log2(limit))==power)
        stop = int(limit[ids].max())
        for j in range(0,stop,256):
            ix = ids[limit[ids]>j]
            k = np.arange(j,min(j+256,stop))
            for start in range(0,len(ix),4096):
                r = ix[start:start+4096,None]
                surv = q[r]*ndtr((m[r]-np.log(k+.5))/s[r])
                out[r[:,0]] += ((surv-(k<y[r]))**2).sum(1)
    return out


def weights(ids):
    _,idx,n = np.unique(ids,return_inverse=True,return_counts=True)
    return 1/n[idx]


def point(y,x,w):
    e = x-y
    pos = y>0
    return dict(mae=np.average(abs(e),weights=w),rmse=np.sqrt(np.average(e*e,weights=w)),
                mape_pct=100*np.average(abs(e[pos])/y[pos],weights=w[pos]) if pos.any() else None,
                bias=np.average(e,weights=w))


def severe(label,prob,w):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y = np.asarray(label,bool)
    pred = prob>=.5
    assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
    tn,fp,fn,tp = np.bincount(2*y.astype(int)+pred,weights=w,minlength=4)
    bins = np.minimum((prob*10).astype(int),9)
    mass = np.bincount(bins,weights=w,minlength=10)
    pos = np.bincount(bins,weights=w*y,minlength=10)
    expected = np.bincount(bins,weights=w*prob,minlength=10)
    both = y.any() and not y.all()
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tn+tp)/w.sum(),precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                prevalence=np.average(y,weights=w),brier=np.average((prob-y)**2,weights=w),
                ece=abs(expected-pos).sum()/w.sum(),
                roc_auc=roc_auc_score(y,prob,sample_weight=w) if both else None,
                pr_auc=average_precision_score(y,prob,sample_weight=w) if both else None),np.stack(
                    [np.bincount(bins,minlength=10),mass,pos,expected],axis=1)
