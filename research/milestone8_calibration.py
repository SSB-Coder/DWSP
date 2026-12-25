"""Reproducible post-proposal calibration. No test results enter these functions."""
from copy import deepcopy
import numpy as np
import math

def canonical_tag(tag):
    return 'A'+tag[1:] if tag[0] in 'CD' else tag

def transform(p,coef):
    v=np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6)
    z=np.clip(coef[0]+coef[1]*np.log(v/(1-v)),-30,30)
    return 1/(1+np.exp(-z))

def fit(prob,target):
    # Ridge-regularized logistic model on the log odds. Slope constrained nonnegative.
    p=np.clip(np.array(prob),1e-6,1-1e-6)
    x=np.stack([np.ones_like(p),np.log(p/(1-p))],axis=1)
    y=np.array(target,float)
    initial=np.array([0.,1.])
    t=initial.copy()
    lam=np.diag([1.,4.])
    def loss(u):return np.sum(np.logaddexp(0,x@u)-y*(x@u))+.5*(u-initial)@lam@(u-initial)
    for _ in range(32):
        out=transform(p,t)
        grad=x.T@(out-y)+lam@(t-initial)
        h=(x.T*(out*(1-out)))@x+lam
        step=np.linalg.solve(h,grad)
        if t[1]==0 and grad[1]>0:step=np.array([grad[0]/h[0,0],0.])
        nxt=t
        for j in range(18):
            v=t-step*2.**(-j)
            v[1]=max(0.,v[1])
            if loss(v)<loss(t):nxt=v;break
        if np.linalg.norm(nxt-t)<1e-9:break
        t=nxt
    assert np.isfinite(t).all()
    return t.tolist()

def calibrate(raw,val):
    assert len(val)==40 and len(raw)==21
    coefs={}
    for tag,actions in raw.items():
        k=tag[0]
        y=[r['events'][canonical_tag(tag)] for r in val]
        coefs[tag]={}
        for col in (4,2,3):
            if k in 'AB' or (k=='C' and col!=4) or (k=='D' and col==4):continue
            coefs[tag][str(col)]=fit([a['forecast'][col] for a in actions[650:690]],
                [t['strict'] if col==4 else t['harm'] if col==2 else t['lost']/8 for t in y])
    return coefs

def adjusted(raw,coefs):
    result={}
    for tag,source in raw.items():
        rows=deepcopy(source)
        x=np.array([r['forecast'] for r in rows],float)
        y=x.copy()
        for col,m in coefs[tag].items():y[:,int(col)]=transform(x[:,int(col)],m)
        for r,v,p in zip(rows,x,y,strict=True):
            r['raw_score']=r['score']
            r['raw_forecast']=r['forecast']
            r['forecast']=p.tolist()
            # Bernoulli variance, a measure of predictive ambiguity, not epistemic uncertainty.
            r['uncertainty']=float(2*(p[2]*(1-p[2])+p[4]*(1-p[4])))
            r['score']+=float(2*(p[4]-v[4])-1.35*(p[2]-v[2])-2.04*(p[3]-v[3]))
            if tag[0] in 'EFG':r['score']-=.12*r['uncertainty']
            assert math.isfinite(r['score'])
        for lo,hi in [(0,400),(400,600),(600,650)]:
            for j,a in enumerate(sorted(rows[lo:hi],key=lambda q:-q['score']),1):a['rank']=j
        result[tag]=rows
    return result

def thresholds(actions,val):
    assert len(val)==100
    cuts={}
    for tag,rows in actions.items():
        votes=[]
        for a,q in zip(rows[690:],val[40:],strict=True):
            t=q['events'][canonical_tag(tag)]
            votes.append((a['score'],2*t['strict']-1.35*t['harm']-.255*t['lost']-.06))
        options=[]
        for threshold in [min(a for a,b in votes)-.01]+[a for a,b in votes]:
            kept=[b for a,b in votes if a>threshold]
            options.append((sum(kept),-len(kept),threshold))
        reward,neg,cut=max(options)
        cuts[tag]=dict(cut=cut,kept=-neg,reward=reward,clean_edits=sum(a>cut for a,b in votes[40:]))
    return cuts
