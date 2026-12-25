"""Thermal audit on real workloads. No persistent model changes."""
from thermal_guard import GPU, clock
import os,sys,math,json,hashlib,time,gc
from pathlib import Path
from contextlib import nullcontext
root=Path(os.environ['DWSP_THERMAL'])
assert (root/'memory.max').read_text().strip()==str(5*2**30) and (root/'memory.swap.max').read_text().strip()=='0'
from performance_audit import *
from milestone6 import fine6,mmlu_items
from milestone5_graph import intervene5
from dwsp_locality_mmlu import prepare,score as mscore
stage=sys.argv[1]
device=GPU()
def duty(k,t):
    # Mandatory thermal derating on ALL arms, including reference A.
    ceiling=1 if t<73 else .90 if t==73 else .80 if t==74 else .65 if t==75 else .48 if t==76 else .28
    if k in 'EF':
        return min(ceiling,max(.23,1-.105*max(0,t-70)))
    return min(ceiling,dict(A=1,B=.95,C=.90,D=.8)[k])
def settle():
    torch.cuda.synchronize()
    start=clock()
    while device.temp()>68:
        if clock()-start>100:raise RuntimeError('too warm to reset')
        time.sleep(.18)
    return clock()
class Timer:
    def __init__(self,k):
        self.k=k;self.delay=0.;self.units=0;self.limited=0
        torch.cuda.reset_peak_memory_stats()
        self.start=self.last=settle();self.initial=device.temp()
    def pace(self,*_):
        torch.cuda.synchronize()
        t=device.temp();u=duty(self.k,t)
        active=min(.6,clock()-self.last)
        self.units+=1;self.limited+=int(u<1)
        if u<1:
            dt=active*(1/u-1)
            time.sleep(dt);self.delay+=dt
        self.last=clock()
    def finish(self,n,details):
        torch.cuda.synchronize();end=clock();temp=device.temp()
        reset=settle()
        r=dict(arm=self.k,n=n,start=self.start,end=end,reset=reset,initial=self.initial,final=temp,delay=self.delay,units=self.units,limited=self.limited,peak=peak(),**details)
        print(json.dumps(r,allow_nan=False),flush=True)
        print(stage,n,self.k,'work',round(end-self.start,2),'cycle',round(reset-self.start,2),'temp',self.initial,temp,'peak MiB',r['peak'],'hash',r['digest'][:9],file=sys.stderr,flush=True)
        return r['digest']
def hashed(x):return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def orders():
    if stage=='pilot':return ['AF']
    if stage in ('verify','retest'):return ['A'+sys.argv[2],sys.argv[2]+'A']
    return ['ACFEDB','BDEFCA']
def qwen():
    spec=protocol()
    general=mmlu_items()
    assert [r['id'] for r in general]==spec['mmlu']
    with GPUModels(controller=False) as m:
        model=activate(m);norms=layer_norms(m)
        for n,seq in enumerate(orders()):
            idx=(1 if stage=='pilot' else 12 if stage=='qwen' else 14)+n
            case=dev('train',idx)
            assert case['case_id']==spec['train'][idx]
            rows=cfrows(case,True)
            assert len(rows)==18
            with torch.no_grad():shapes=[s for _,_,s in fixed_batches(m,rows)]
            count=3 if stage=='pilot' else 32 if stage=='qwen' else 64
            actions=list(trial_actions(idx,count))
            start=(idx-1 if idx<12 else idx-12)*14
            items=general[start:start+(4 if stage=='pilot' else 14)]
            side=m._tokenizer.padding_side
            batches,letters=prepare(m._tokenizer,items)
            m._tokenizer.padding_side=side
            ids=[r['id'] for r in items]
            def mm():
                pred=[]
                for batch in batches:
                    pred.extend(mscore(model,[batch],letters));timer.pace()
                return pred
            ref=None
            warm=compiled(m,rows)()
            for k in seq:
                timer=Timer(k)
                ev=signals(m,case,norms)
                fine=fine6(ev)
                timer.pace()
                eff,change=intervene5(m,case,idx%24)
                with torch.no_grad():
                    cent=torch.cat([m.matrix(i).float().reshape(-1,8,768).mean(-1).T for i in range(24)])
                    norm=torch.nn.functional.normalize(cent,dim=1)
                    graph=norm@norm.T
                gh=hashlib.sha256(fine.tobytes())
                for a in (eff,change,graph,ev[0]):
                    assert a.isfinite().all()
                    gh.update(a.detach().cpu().numpy().tobytes())
                timer.pace()
                t1=clock()
                plain=mm()
                t2=clock()
                mode='short' if k=='F' else 'original'
                test=make_score(m,rows,mode)
                def call():
                    with (short_prefill() if k=='F' else nullcontext()):return test()
                before=call()
                assert before==warm
                timer.pace()
                results=[];deltas=[]
                for req in actions:
                    with patch(m,action6(m,case,ev,req)) as change:
                        results.append(call());deltas.append(change)
                    timer.pace()
                assert call()==before
                timer.pace()
                t3=clock()
                with patch(m,action6(m,case,ev,actions[0])):after=mm()
                assert call()==before
                timer.pace()
                assert len(after)==len(plain)==len(ids)
                flat=[before]+results
                assert all(len(row)==18 and all(math.isfinite(x) for x in row) for row in flat)
                h=hashed([gh.hexdigest(),flat,deltas,plain,after])
                digest=timer.finish(n,dict(idx=idx,subject=case['case_id'],shapes=shapes,edits=count,
                    graph=gh.hexdigest(),margins=hashed(flat),changes=hashed(deltas),restored=True,mmlu=ids,pred=[plain,after],digest=h,times=[t1,t2,t3]))
                if ref is None:ref=digest
                assert ref==digest,'numerical mismatch'
                del test,ev,eff,graph
def train():
    import audit_training as a
    from torch.optim.optimizer import register_optimizer_step_post_hook
    torch.use_deterministic_algorithms(True)
    x,c,_,_,hist,clean=a.p4.inputs4(False)
    groups=a.p4.sets4(hist,clean)
    x=a.graph_input(x)
    node=[]
    hashes=a.read(a.P/'develop6.done')['files']
    for i in range(0,520,20):
        path=a.P/f'dev_{i}.npz'
        assert a.sha(path)==hashes[i//20]
        with a.np.load(path) as z:node.append(z['fine'])
    node=torch.tensor(a.np.concatenate(node),device='cuda').float()/127
    node=((node-node[:400].mean((0,1,2)))/node[:400].std((0,1,2)).clamp_min(.001)).clamp(-5,5)
    dyn=a.dynamic(x,node,32)
    a.measure(x,c,groups,'E',1,2101,False)
    for n,seq in enumerate(orders()):
        seed=[2101,2111,2107,2117][n+2*(stage=='retest')]
        ref=None
        for k in seq:
            gc.collect()
            timer=Timer(k)
            hook=register_optimizer_step_post_hook(timer.pace)
            log=[]
            try:
                for name,j in [('M',1),('E',2),('G',0),('M',0),('E',1),('G',2)]*(2 if stage=='retest' else 1):
                    rec,vec=a.measure(dyn if name=='M' else x,c,groups,name,j,seed,False)
                    log.append([name,j,rec['digest'],rec['loss']])
                    del vec
            finally:hook.remove()
            assert timer.units==44*len(log)
            digest=timer.finish(n,dict(seed=seed,checks=log,digest=hashed(log)))
            if ref is None:ref=digest
            assert ref==digest,'training mismatch'
if __name__=='__main__':
    torch.manual_seed(4761);fit_check()
    if stage in ('train','retest'):train()
    else:qwen()
