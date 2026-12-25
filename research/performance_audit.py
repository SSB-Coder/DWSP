"""Read-only measurement on CounterFact training requests, with exact patch restoration."""
import json,os,sys,time,gc,random,math,hashlib
from contextlib import nullcontext
from pathlib import Path
from audit_scoring import *
from milestone6_collect import (fit_check,GPUModels,activate,layer_norms,dev,signals,patch,action6,proposal,peak,outcome)
from milestone6_policy import protocol

def stamp():
    torch.cuda.synchronize()
    return time.monotonic()
def timed(fn):
    a=stamp();value=fn();return value,[a,stamp()]
def trial_actions(i,count):
    rng=random.Random(6000+i)
    for j in range(count):
        p=[rng.uniform(-1.6,1.6) for _ in range(12)]
        a=proposal((i*3+j*7)%24,p,j%12==7,.6)
        if j%4==1:a.update(mode='sparse',groups=[rng.uniform(-1,1) for _ in range(32)])
        elif j%4==2:a.update(mode='direct',fine=1.)
        yield a

def profile(m,c,ev,rows,actions,mode):
    gc.collect();torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with (nullcontext() if mode=='original' else short_prefill()):
        begin=stamp()
        score=make_score(m,rows,mode)
        base=score()
        tick=stamp()
        steps=[];scores=[base];changes=[]
        for req in actions:
            t=[stamp()]
            parts=action6(m,c,ev,req);t.append(stamp())
            with patch(m,parts) as delta:
                t.append(stamp());after=score();t.append(stamp())
            t.append(stamp())
            steps.append(t);scores.append(after);changes.append(delta)
        roll=score()
        assert roll==base
        span=[begin,stamp()]
        assert all(math.isfinite(z) for row in scores for z in row)
        result=dict(mode=mode,span=span,setup=[begin,tick],steps=steps,peak=peak(),reserved=torch.cuda.max_memory_reserved()//2**20,
                    restored=True,digest=hashlib.sha256(json.dumps([scores,changes]).encode()).hexdigest())
        return result,scores,changes

def score_audit(stage):
    test=stage=='pilot'
    selected=[0] if test else [0,1,2,3,4,5] if stage=='score' else [6,7,8,9,10,11]
    spec=protocol()
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        obs=[]
        for idx,i in enumerate(selected):
            c=dev('train',i)
            assert c['case_id']==spec['train'][i]
            ev,signal_time=timed(lambda:signals(m,c,norms))
            rows=cfrows(c,True)
            assert len(rows)==18
            with torch.no_grad():shapes=[s for _,_,s in fixed_batches(m,rows)]
            actions=list(trial_actions(i,4 if test else 40))
            modes=['original','short','graph'] if stage!='confirm' else ['original','short']
            if not test:
                modes=modes[idx%len(modes):]+modes[:idx%len(modes)]
                if (idx//3)%2 and stage=='score':modes.reverse()
            if idx==0:compiled(m,rows)()
            logs={}
            for mode in modes:
                logs[mode]=profile(m,c,ev,rows,actions,mode)
                print(i,mode,round(logs[mode][0]['span'][1]-logs[mode][0]['span'][0],3),logs[mode][0]['peak'],file=sys.stderr,flush=True)
            _,ref,before=logs['original']
            summary=[]
            for mode,(stat,scores,changes) in logs.items():
                assert changes==before and len(scores)==len(ref)
                diffs=[abs(x-y) for a,b in zip(scores,ref,strict=True) for x,y in zip(a,b,strict=True)]
                stat.update(max_diff=max(diffs),unequal=sum(d!=0 for d in diffs),margins=len(diffs),
                  outcome_changes=sum(outcome(scores[0],a)!=outcome(ref[0],b) for a,b in zip(scores[1:],ref[1:])),
                  sign_flips=sum((x>0)!=(y>0) for a,b in zip(scores,ref) for x,y in zip(a,b)))
                summary.append(stat)
                print(mode,'differences',stat['unequal'],stat['max_diff'],file=sys.stderr)
            obs.append(dict(index=i,id=c['case_id'],shapes=shapes,signals=signal_time,rows=summary))
        return obs

if __name__=='__main__':
    root=Path(os.environ['DWSP_AUDIT'])
    assert (root/'memory.max').read_text().strip()==str(5*2**30) and (root/'memory.swap.max').read_text().strip()=='0'
    torch.manual_seed(4761)
    pre=fit_check()
    stage=sys.argv[1]
    if stage.startswith('train'):
        from audit_training import training
        result=training(stage)
    else:result=score_audit(stage)
    print(json.dumps(dict(preflight=pre,results=result),separators=(',',':'),allow_nan=False))
