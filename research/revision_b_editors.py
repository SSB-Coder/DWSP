"""Validation tuning and common-case comparison of six recipes. Local adaptations only."""
from revision_b_trials import *
import milestone9_baselines as mb
from milestone2_eval import request_loss, dense_delta
from contextlib import ExitStack
from torch import nn
METHODS=['F','G','FT','LoRA','rankOne','distributed']
SCALES=(1.,.5,.25)
STEPS=(1,3,6)

def dense(m,c,method,budgets,test,base):
    # Return the most recent safe BF16 delta up to the first visible locality failure.
    j=18
    layer=m.layers()[j].mlp.down_proj
    w=layer.weight
    prompts=c['groups']['rewrite']+c['groups']['seen_paraphrase']
    visible=m9.compiled(m,c['groups']['seen_neighbors'])
    initial=visible()
    assert len(initial)==2
    begin=stamp()
    before=w.detach().clone()
    result={};losses=[]
    accepted=0;last=None
    if method=='LoRA':
        torch.manual_seed(mb.adjust.__globals__['SEED']+c['case_id'])
        A=nn.Parameter(.012*torch.randn(4,w.shape[1],device='cuda'))
        D=nn.Parameter(torch.zeros(w.shape[0],4,device='cuda'))
        opt=torch.optim.AdamW([A,D],lr=.008)
    def hook(mod,args,out):return out+((args[0].detach().float()@A.T)@D.T).to(out.dtype)
    try:
        for step in range(1,max(budgets)+1):
            if method=='FT':
                w.requires_grad_(True)
                loss=request_loss(m,c,prompts[(step-1)%2])
                grad=torch.autograd.grad(loss,w)[0].float()
                with torch.no_grad():
                    w.sub_((grad/grad.norm().clamp_min(1e-8)*.25).to(w.dtype))
                    del grad
                    delta=w.detach().float()-before.float()
                    candidate=w.detach().clone()
                    w.copy_(before)
                w.requires_grad_(False)
            else:
                h=layer.register_forward_hook(hook)
                try:
                    opt.zero_grad(set_to_none=True)
                    loss=request_loss(m,c,prompts[(step-1)%2])
                    loss.backward();opt.step()
                finally:h.remove()
                delta=(D@A).detach()
            losses.append(float(loss.detach()));del loss
            with dense_delta(m,j,delta) as changes:
                margins=visible()
                safe=not any(a>0 and b<=0 for a,b in zip(initial,margins,strict=True))
                if safe:accepted=step
            if safe:last=delta.to(torch.bfloat16)
            del delta
            if step in budgets or not safe:
                # Only read hidden outcomes after the acceptance decision.
                entry=dict(after=base,change=[],accepted_steps=0)
                if last is not None:
                    with dense_delta(m,j,last) as changes:
                        entry=dict(after=test(),change=changes,accepted_steps=accepted)
                for limit in budgets:
                    if limit==step or (not safe and limit>step):
                        result[STEPS.index(limit)]=dict(entry,fit_apply_score_s=round(stamp()-begin,5),
                            rejected=not safe,visible_before=initial,visible_last=margins,loss=losses[:])
            if not safe:break
            if method=='FT':
                with torch.no_grad():w.copy_(candidate)
                del candidate
    finally:
        w.requires_grad_(False)
        with torch.no_grad():w.copy_(before)
        assert torch.equal(w.view(torch.int16),before.view(torch.int16))
    assert test()==base and set(result)=={STEPS.index(q) for q in budgets}
    return result

def run(stage,arg,pr):
    assert arg in ['tune','test']
    tune=arg=='tune'
    act,dep=locked(pr,'main')
    if tune:
        settings={k:[0,1,2] for k in METHODS}
        panel=patients_validation(pr);indices=list(range(40))
    else:
        q=require('conventional_tune')
        dep=digest([dep,q['files']])
        settings={k:[v] for k,v in q['meta']['chosen'].items()}
        panel=m9.cases();indices=pr['comparison']
    dep=digest([dep,settings,indices])
    with m9.GPUModels(controller=False) as m:
        m9.activate(m);norms=m9.layer_norms(m)
        def case(i):
            c=panel[i];start=stamp()
            assert c['case_id']==pr['validation' if tune else 'cf'][i]
            signals=m9.signals(m,c,norms)
            inputs_time=stamp()-start
            test=m9.compiled(m,m9.cfrows(c,True))
            base=test();results={}
            if not tune:assert base==ev.getrow(i)['before']
            for arm in 'FG':
                for seed in pr['seeds']:
                    tag=arm+str(seed)
                    for z in settings[arm]:
                        start=stamp()
                        a=act[tag][i+800 if tune else i]
                        parts=[(e,s*SCALES[z]) for e,s in m9.action6(m,c,signals,a)]
                        with m9.patch(m,parts) as changes:
                            tm=stamp()-start
                            after=test()
                        results[f'{tag}_{z}']=dict(after=after,change=changes,apply_s=tm,fit_apply_score_s=stamp()-start)
            assert base==test()
            for k in ('FT','LoRA'):
                out=dense(m,c,k,[STEPS[z] for z in settings[k]],test,base)
                for z,data in out.items():results[f'{k}_{z}']=data
            g=c['groups'];prompts=g['rewrite']+g['seen_paraphrase']
            start=stamp()
            fit=mb.optimize_edit(m,c['subject'],prompts,g['seen_neighbors'],18,'subject')
            fit_s=stamp()-start
            for method in ('rankOne','distributed'):
                for z in settings[method]:
                    start=stamp()
                    with ExitStack() as stack:
                        changes=[]
                        if method=='rankOne':changes=stack.enter_context(m9.patch(m,[(fit,SCALES[z])]))
                        else:
                            for j in [14,16,18]:
                                examples=[mb.encode_prompt(m._tokenizer,q[1],c['subject']) for q in prompts+g['seen_neighbors']]
                                keys=mb.capture_inputs(m._model,m.layers()[j].mlp.down_proj,examples)
                                key=mb.edit_key([keys[t][examples[t]['subject']] for t in range(2)],[v[-32:] for v in keys[2:]])
                                edit=dict(layer=j,key=key,vector=fit['vector'])
                                changes.extend(stack.enter_context(m9.patch(m,[(edit,SCALES[z]/3)])))
                        tm=stamp()-start
                        after=test()
                    results[f'{method}_{z}']=dict(after=after,change=changes,fit_s=fit_s,apply_s=tm,fit_apply_score_s=stamp()-start+fit_s)
                    assert test()==base
            return dict(index=i,id=c['case_id'],before=base,events=results,signal_s=inputs_time)
        files=blocks(stage,indices,dep,case)
    info=dict(settings=settings,dependency=dep,labels='local single-layer and distributed adaptations')
    if tune:
        records=list(collect(files));scores={};chosen={}
        for method in METHODS:
            tags=[method+str(seed) for seed in pr['seeds']] if method in ('F','G') else [method]
            scores[method]=[]
            for z in settings[method]:
                strict,harm,lost=np.mean([event(r['before'],r['events'][f'{tag}_{z}']['after'])[:3] for r in records for tag in tags],axis=0)
                scores[method].append([float(2*strict-1.35*harm-2.04*lost/8),float(strict),-float(harm)])
            chosen[method]=max(settings[method],key=lambda z:scores[method][z])
        info.update(validation=scores,chosen=chosen)
    return files,info
