"""After the decision lock, evaluate all eight versions. Real Qwen patches are temporary."""
from milestone3_policy import *
def getrow(i):
    return get(P/f'cf_{i//5*5}.gz')[i%5]
def score_fn(m,c,i,zs):
    if i<200:
        rows=cfrows(c,True)
        assert len(rows)==18 and len(c['groups']['counterfact_plus'])==8
        return compiled(m,rows)
    return measure_for(m,c,i,zs)
def evaluate3():
    fit_check()
    lock,plan=locked3()
    cs=cases();zs=read(Path('data/zsre_mend_eval.json'))
    hashes=[]
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for off in range(0,300,5):
            path=P/f'cf_{off}.gz'
            if path.exists():
                assert [v['id'] for v in get(path)]==[v['id'] for v in plan[off:off+5]]
                hashes.append(sha(path))
                continue
            block=[]
            for i in range(off,off+5):
                c=cs[i];r=plan[i]
                assert c['case_id']==r['id']
                ev=signals(m,c,norms)
                saved=get(P/f'features_{i//20*20}.gz')[i%20]
                assert (torch.tensor(saved['feat'],device='cuda')-ev[0]).abs().max()<.001
                trial=score_fn(m,c,i,zs)
                a=trial()
                row=dict(id=c['case_id'],before=a,events={})
                if i<4:row['reference']=compiled(m,cfrows(c,False))()
                for tag in TAGS:
                    b=r['arms'][tag]
                    # Measure all proposals to separate ranking and action quality, even when abstaining.
                    with patch(m,materialize(m,c,ev,b)) as delta:
                        after=trial()
                        row['events'][tag]=dict(after=after,change=delta)
                assert trial()==a
                block.append(row)
            put(path,block)
            hashes.append(sha(path))
            print('forced and selected scores',off+5,'of 300',peak())
    return dict(files=hashes,lock=sha(P/'freeze3.done'),peak=peak())
def language3():
    fit_check()
    lock,plan=locked3()
    cs=cases();spec=protocol()
    with GPUModels(controller=False) as m:
        model=activate(m);norms=layer_norms(m)
        todo=spec['forced']+list(range(300,320))
        for offset in range(0,44,4):
            path=P/f'gen_{offset}.gz'
            if path.exists():continue
            block=[]
            for i in todo[offset:offset+4]:
                c=cs[i]
                ev=signals(m,c,norms)
                assert c['case_id']==plan[i]['id']
                if i<200:
                    prompts=[q[1] for q in cfrows(c,False)[:2]]
                    gold=[c['new']]
                else:
                    prompts=[c['groups']['rewrite'][0][1]]+c['multi']['questions']
                    gold=[c['multi']['new_answer']]+c['multi']['new_answer_alias']
                def gen():return generate_text(m,[p.rstrip() for p in prompts],12)
                before=gen()
                events={}
                for tag in FIRST:
                    with patch(m,materialize(m,c,ev,plan[i]['arms'][tag])) as delta:
                        events[tag]=dict(text=gen(),change=delta)
                block.append(dict(index=i,id=c['case_id'],prompts=prompts,gold=gold,before=before,events=events))
            put(path,block)
            print('generation',offset+4,'of 44',peak())
    return dict(indices=todo)
def mmlu3():
    from dwsp_locality_mmlu import prepare,score
    fit_check()
    _,plan=locked3();spec=protocol();cs=cases()
    general=mmlu_items()
    assert [r['id'] for r in general]==spec['mmlu']
    with GPUModels(controller=False) as m:
        model=activate(m);norms=layer_norms(m)
        batches,letters=prepare(m._tokenizer,general)
        base=score(model,batches,letters)
        after={}
        for i in spec['general']:
            ev=signals(m,cs[i],norms)
            after[i]={}
            for tag in FIRST:
                with patch(m,materialize(m,cs[i],ev,plan[i]['arms'][tag])) as change:
                    assert change==getrow(i)['events'][tag]['change']
                    after[i][tag]=score(model,batches,letters)
            assert score(model,batches,letters)==base
            print('MMLU-Pro',i,peak())
    return dict(ids=[r['id'] for r in general],gold=[r['gold'] for r in general],before=base,events=after,peak=peak())
def replay3():
    fit_check()
    _,ds=locked3()
    cs=cases();zs=read(Path('data/zsre_mend_eval.json'))
    out=[]
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for i in [0,50,100,150,200,250]:
            c=cs[i];orig=getrow(i)
            trial=score_fn(m,c,i,zs)
            a=trial()
            ev=signals(m,c,norms)
            for tag in FIRST:
                t=orig['events'][tag]
                with patch(m,materialize(m,c,ev,ds[i]['arms'][tag])) as change:
                    b=trial()
                    out.append(dict(index=i,tag=tag,before=a==orig['before'],after=b==t['after'],change=change==t['change']))
            assert a==trial()
    return dict(checks=out,peak=peak())

@torch.no_grad()
def bool3():
    spec,_=locked3()
    from copy import deepcopy
    import dwsp_locality_train as n
    sys.path.insert(0,'.cache/boolq-reader')
    import duckdb
    assert sha(n.BOOLQ)==protocol()['hashes']['boolq_validation.parquet']
    rows=duckdb.sql("SELECT passage, question, answer FROM 'data/boolq_validation.parquet'").fetchall()
    order=sorted(range(len(rows)),key=lambda i:len(rows[i][0]))
    assert len(order)==3270
    y=torch.tensor([rows[i][2] for i in order])
    d=n.load_model()
    adapters={}
    for tag in FIRST:
        if tag[0] in 'CD':continue
        adapters[tag]=restore3(tag[0],SEEDS[0]).model.head
    held=[];idx=[];native=d._run
    length=sys.modules[d.__class__.__module__]._length
    def intercept(items):
        idx[:]=sorted(range(len(items)),key=lambda j:length(items[j]),reverse=True)
        return native(items)
    d._run=intercept
    tap=d.head.register_forward_pre_hook(lambda mod,args:held.append(args))
    scores={k:[] for k in ['base',*adapters]}
    for i in range(0,len(order),4):
        held.clear()
        requests=[(rows[j][0],{'q':{'type':'noul','instructions':rows[j][1].rstrip('?')+'?'}}) for j in order[i:i+4]]
        ans=d.system_one_batch(requests)
        assert len(held)==1
        base=torch.tensor([q['answers']['q']['noul'] for q in ans])
        for v,h in [('base',d.head),*adapters.items()]:
            z=h(*held[0])[torch.tensor(idx).argsort()]
            pred=((z[:,1]-z[:,0])/1.6663223505020142).sigmoid().cpu()
            if v=='base':assert (pred-base).abs().max()<.00005
            scores[v].extend(pred.tolist())
        held.clear()
        if i%400==0:tick(i,3270)
    tap.remove()
    for tag in FIRST:
        if tag[0] in 'CD':scores[tag]=scores['base']
    result={v:int(((torch.tensor(p)>=.5)==y).sum()) for v,p in scores.items()}
    put(P/'boolq.gz',dict(scores=scores,gold=y.tolist(),ids=order))
    return dict(peak=peak(),right=result,bypass=['C2101','D2101'])





