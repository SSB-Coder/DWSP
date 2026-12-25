"""Matched sparse controller with per-layer MLP instead of a decision transformer."""
from milestone6_policy import Adapt6
import torch
from torch import nn
class Numerical(Adapt6):
    def __init__(self,seed,k):
        nn.Module.__init__(self)
        assert k in ('M','N')
        k={'M':'H','N':'I'}[k]
        self.k=k;self.direct=False;self.sparse=self.consequence=self.conditioned=True
        torch.manual_seed(seed+771)
        self.model=nn.Module()
        self.model.head=nn.Sequential(nn.Linear(436,160),nn.GELU(),nn.Linear(160,1024),nn.LayerNorm(1024)).cuda()
        self.score=nn.Linear(1024,1).cuda()
        self.control=nn.Linear(1024,12).cuda()
        self.choice=nn.Linear(1024,3).cuda()
        self.predict=nn.Linear(1024,5).cuda()
        self.mods=nn.Linear(18,1024,bias=False).cuda()
        self.post=nn.Linear(1024,4).cuda()
        self.causes=nn.Linear(1024,3).cuda()
        self.child=nn.Linear(1024,32).cuda()
        self.risk=nn.Sequential(nn.Linear(1024,64),nn.GELU(),nn.Linear(64,5)).cuda()
        self.embed=nn.Sequential(nn.Linear(1024,32,bias=False),nn.Linear(32,1024,bias=False)).cuda() if k=='I' else None
        self.eval()
    def state3(self,x,c):
        h=self.model.head(x)
        if self.embed is not None:h=h+self.embed(c.mean(1))[:,None]
        q=self.choice(h)
        q=torch.cat([torch.full_like(q[...,:1],-80.),q[...,1:]],-1)
        return h,self.score(h).squeeze(-1),1.85*self.control(h).tanh(),q

# Only imported by a dedicated numeric worker. Map H/I onto fit6's ordinary M/N
# schedule so the legacy full-head H exception cannot change H's learning rate.
import milestone6_policy as policy
_original_fit6=policy.fit6
def matched_fit(k,*args,**kwargs):
    return _original_fit6({'H':'M','I':'N'}[k],*args,**kwargs)
policy.fit6=matched_fit
