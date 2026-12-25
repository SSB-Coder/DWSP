"""Paired revision fits. Keep M9 input order, matched feedback and frozen training rule."""
from revision_b_lock import *
import milestone9 as m, milestone9_train as t
import milestone6_policy as p
import torch, gc
from torch import nn

class Prime(p.Adapt6):
    def __init__(self,seed,k):
        assert k=='N'
        super().__init__(seed,'N')
        self.model.head.requires_grad_(True)
        assert all(v.requires_grad for v in self.model.head.parameters())

def train(task,seed):
    x,c,raw,node,groups=t.data9()
    xx=t.dynamic(t.graph_input(x),node)
    assert xx.shape==(1570,24,436)
    agents={};stats={};outcomes={};actions={}
    arms={'pair':{'M':'F','N':'G'},'prime':{'N':'P'},'numeric':{'H':'H','I':'I'}}[task]
    if task!='pair':
        require(f'pair_{seed}')
        shared=readb(f'pair_{seed}.gz')['feedback']
    factory=p.Adapt6
    if task=='prime':p.Adapt6=Prime
    if task=='numeric':
        from revision_b_numeric import Numerical
        p.Adapt6=Numerical
    try:
        for key,arm in arms.items():
            print('supervised start',arm,seed)
            model,stats[arm]=p.fit6(key,seed,xx,c,groups)
            agents[key]=model
            print('supervised done',arm,seed,stats[arm]['trainable'],stats[arm]['drift'],m.peak())
            gc.collect();torch.cuda.empty_cache()
    finally:p.Adapt6=factory
    sparse=groups[5]
    del groups,x,raw
    gc.collect();torch.cuda.empty_cache()
    feedback=p.feedback6(agents,xx[:400],c[:400],seed)
    assert len(feedback)==256
    if task=='pair':shared=feedback
    todo=torch.tensor([*range(520,1570),*range(400,480),*range(500,520)],device='cuda')
    dose=t.dose_records()
    for key,arm in arms.items():
        model=agents[key]
        assert model.sparse and model.consequence
        with torch.no_grad():
            h=torch.cat([model.state3(a,b)[0] for a,b in zip(xx[:400].split(32),c[:400].split(32))])
        base,hist=t.train_outcome(model,h,node,sparse,shared,seed,True)
        net,text,history=t.refine(model,base,h,node,dose,seed,True)
        outcomes[arm]=dict(base=hist,refine=history)
        rows=[]
        for b in todo.split(32):rows.extend(t.propose9(model,net,xx[b],c[b],node[b],text))
        assert len(rows)==1150
        for lo,hi in [(0,800),(800,1000),(1000,1050)]:
            for j,i in enumerate(sorted(range(lo,hi),key=lambda i:-rows[i]['score'])):rows[i]['rank']=j+1
        # Keep all CounterFact and validation proposals only. No new zsRE or multi-hop edits.
        actions[arm]=rows[:800]+rows[1050:1090]
        print('proposals',arm,len(actions[arm]),m.peak())
        del net,text,base,h
    path=f'{task}_{seed}.gz'
    digest=emit(path,dict(actions=actions,feedback=feedback,supervised=stats,residual=outcomes))
    return {path:digest},dict(seed=seed,arms=list(actions),proposals=840*len(arms))
