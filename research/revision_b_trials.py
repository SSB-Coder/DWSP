"""Frozen Strategy B evaluation. Five-case rollback-checked checkpoints."""
import random
import numpy as np
import torch
from revision_b_blocks import *
import milestone9 as m9
import milestone9_eval as ev
import milestone9_calibration as cal
from milestone9_results import event

def stamp():
    torch.cuda.synchronize()
    return time.monotonic()
def proposals(pr,kind):
    actions={};deps={}
    for seed in pr['seeds']+([pr['repeat']] if kind=='main' else []):
        for part in (['pair','prime'] if kind=='main' and seed!=pr['repeat'] else ['pair'] if kind=='main' else ['numeric']):
            fp=f'{part}_{seed}'
            info=require(fp)
            deps[fp]=info['files'][fp+'.gz']
            data=readb(fp+'.gz')
            for arm,rows in data['actions'].items():
                assert len(rows)==840
                actions[arm+str(seed)]=rows
    assert len(actions)==(17 if kind=='main' else 10)
    return actions,deps
def rules(pr):
    acts={}
    for name in ['J1','J2','J18','J19','J20']+['JR'+str(s) for s in pr['seeds']]:
        rng=random.Random(str(pr['heuristic'])+name)
        ranks=rng.sample(range(1,801),800)
        acts[name]=[dict(layers=[rng.randrange(24) if name.startswith('JR') else int(name[1:])],params=[[0.]*12],
            mode='sparse',up=False,fine=.5,groups=[1.]*8+[0.]*24,score=float(801-r),rank=r) for r in ranks]
    return acts
def patients_validation(pr):
    panel=[m9.dev('val',i) for i in range(40)]
    assert [v['case_id'] for v in panel]==pr['validation']
    return panel
def validation(stage,kind,pr):
    act,deps=proposals(pr,kind)
    panel=patients_validation(pr)
    tag_commit=digest(deps)
    with m9.GPUModels(controller=False) as m:
        m9.activate(m);norms=m9.layer_norms(m)
        def case(i):
            c=panel[i]
            signals=m9.signals(m,c,norms)
            score=m9.compiled(m,m9.cfrows(c,False))
            before=score()
            results={}
            for tag,v in act.items():
                with m9.patch(m,m9.action6(m,c,signals,v[800+i])) as change:
                    results[tag]=dict(after=score(),change=change)
            assert before==score()
            return dict(index=i,id=c['case_id'],before=before,events=results)
        files=blocks(stage,list(range(40)),tag_commit,case)
    val=list(collect(files))
    params={};ranks={}
    for tag,rows in act.items():
        labels=np.array([event(v['before'],v['events'][tag]['after'])[:3] for v in val])
        params[tag]={}
        for j,target in zip([4,2,3],[labels[:,0],labels[:,1],labels[:,2]/8]):
            params[tag][str(j)]=cal.fit([a['forecast'][j] for a in rows[800:]],target)
        # E,F,G penalty applies identically to every new learned controller.
        calibrated=cal.adjusted({'F':rows},{'F':params[tag]})['F']
        ranks[tag]=[v['rank'] for v in calibrated[:800]]
        assert sorted(ranks[tag])==list(range(1,801))
    if kind=='controls':
        ranks.update({name:[r['rank'] for r in rows] for name,rows in rules(pr).items()})
    file=stage+'_lock.gz'
    files[file]=emit(file,dict(dependencies=deps,params=params,ranks=ranks,rule_hash=digest(rules(pr)) if kind=='controls' else None))
    return files,dict(count=40,arms=list(ranks))
def locked(pr,kind):
    stage='validation_'+kind
    require(stage)
    q=readb(stage+'_lock.gz')
    act,deps=proposals(pr,kind)
    assert deps==q['dependencies']
    for tag,v in act.items():
        assert [r['rank'] for r in cal.adjusted({'F':v},{'F':q['params'][tag]})['F'][:800]]==q['ranks'][tag]
    if kind=='controls':
        J=rules(pr)
        assert digest(J)==q['rule_hash']
        act.update(J)
    assert set(act)==set(q['ranks'])
    return act,digest(q)

def test(stage,kind,begin,pr):
    act,dep=locked(pr,kind)
    cases=m9.cases()
    with m9.GPUModels(controller=False) as m:
        m9.activate(m);norms=m9.layer_norms(m)
        def case(i):
            c=cases[i];assert c['case_id']==pr['cf'][i]
            t=stamp()
            signals=m9.signals(m,c,norms)
            with np.load(OLD9/f'trace_{480+i//20*20}.npz') as z:saved=z['features'][i%20]
            assert torch.equal(torch.tensor(saved,device='cuda'),signals[0].half())
            signal_seconds=stamp()-t
            rows=m9.cfrows(c,True)
            assert len(rows)==18
            trial=m9.compiled(m,rows);before=trial()
            assert before==ev.getrow(i)['before']
            fast=ev.guarded(m,rows,before)
            results={}
            for tag,proposals in act.items():
                a=proposals[i]
                t=stamp()
                with m9.patch(m,m9.action6(m,c,signals,a)) as change:
                    delta_time=stamp()-t
                    if not results:
                        after=trial()
                        if fast is not None and fast()!=after:fast=None
                    else:after=(fast or trial)()
                    assert len(after)==18 and change[0]['layer']==a['layers'][0]
                    results[tag]=dict(after=after,change=change,apply_s=round(delta_time,5),total_s=round(stamp()-t,5))
            assert trial()==before
            if fast is not None:assert fast()==before
            return dict(index=i,id=c['case_id'],before=before,events=results,fast=fast is not None,signal_s=signal_seconds)
        files=blocks(stage,list(range(begin,begin+400)),dep,case)
    return files,dict(count=400,arms=list(act),dependency=dep)
def run(task,arg,pr):
    stage=task+'_'+arg
    if task=='validation' and arg in ('main','controls'):return validation(stage,arg,pr)
    if task in ('main','controls') and arg in ('0','400'):return test(stage,task,int(arg),pr)
    if task=='conventional':
        import revision_b_editors as editors
        return editors.run(stage,arg,pr)
    if task=='generation':
        import revision_b_language as language
        return language.run(stage,arg,pr)
    raise ValueError(stage)
