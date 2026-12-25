"""Frozen proposals on real weights. No observation of outcomes before all decisions are saved."""
from milestone9 import *
from milestone9_calibration import canonical_tag,calibrate,adjusted,thresholds
def decision_hash(ds):
    return hashlib.sha256(json.dumps(ds,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def decision_rows(actions):
    s=protocol()
    ids=s['cf']+[i for i,_ in s['zs']]+s['mq']
    return [dict(id=i,arms={tag:v[j] for tag,v in actions.items()}) for j,i in enumerate(ids)]

from audit_scoring import make_score,short_prefill,fixed_batches,q35
def guarded(m,rows,ref):
    # Limited to the single-prefix-length region validated by the two audits.
    with torch.no_grad():
        shapes=[s for _,_,s in fixed_batches(m,rows)]
    if len(shapes)!=1 or not 17<=shapes[0][1]<=31 or shapes[0][0]!=18 or shapes[0][2]!=36:return None
    if sha(q35.__file__)!='aac2a1bcca88829afc6dbdf83f97155ebf64d800ee9d703af3802a9aebcfcd18':return None
    fast=make_score(m,rows,'short')
    def short():
        with short_prefill():return fast()
    return short if short()==ref else None

def proposals9():
    s=protocol()
    assert sha(P/'boolq.gz')==read(P/'fit91.done')['bool_hash']
    allrows={};control={};digests=[]
    for n,seed in enumerate(SEEDS,1):
        path=P/f'decisions_{seed}.gz'
        receipt=read(P/f'fit9{n}.done')
        assert receipt['seed']==seed and sha(path)==receipt['digest']
        digests.append(receipt['digest'])
        record=get(path)
        allrows.update(record['actions'])
    assert set(allrows)=={t for t in TAGS if t[0] not in 'CD'}
    for t in TAGS:allrows[t]=allrows[canonical_tag(t)]
    assert set(allrows)==set(TAGS) and all(len(t)==1150 for t in allrows.values())
    return decision_rows(allrows),allrows,control,digests
def locked9():
    lock=read(P/'freeze9.done')
    _,acts,controls,hashes=proposals9()
    assert hashes==lock['digests'] and sha(P/'protocol.json')==lock['protocol']
    actions=adjusted(acts,lock['calibration'])
    assert decision_hash(actions)==lock['final_hash']
    return controls,decision_rows(actions)
def freeze9():
    fit_check()
    ds,actions,_,digests=proposals9()
    assert not (P/'cf_0.gz').exists()
    cs=allcases()
    panel=cs[400:480]+cs[1550:1570]
    assert len(panel)==100
    val=[]
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for off in range(0,100,5):
            path=P/f'validation_{off}.gz'
            if not path.exists():
                block=[]
                for i in range(off,off+5):
                    c=panel[i]
                    ev=signals(m,c,norms)
                    trial=compiled(m,cfrows(c,False))
                    a=trial();o={}
                    for tag in TAGS:
                        if tag!=canonical_tag(tag):continue
                        acts=action6(m,c,ev,actions[tag][1050+i])
                        with patch(m,acts) as delta:b=trial()
                        o[tag]=dict(after=b,change=delta,**outcome(a,b))
                    assert trial()==a
                    block.append(dict(id=c['case_id'],before=a,events=o))
                put(path,block)
            for i,rec in enumerate(get(path),off):
                assert panel[i]['case_id']==rec['id']
                val.append(rec)
            print('validation',off+5,'of 100',peak())
    coefs=calibrate(actions,val[:40])
    final=adjusted(actions,coefs)
    cuts=thresholds(final,val)
    assert not (P/'cf_0.gz').exists()
    return dict(cuts=cuts,calibration=coefs,final_hash=decision_hash(final),digests=digests,protocol=sha(P/'protocol.json'),peak=peak(),files=[sha(P/f'validation_{j}.gz') for j in range(0,100,5)])
def blind9():
    fit_check();locked9();cs=cases();data=[]
    with GPUModels(controller=False) as m:
        activate(m)
        for i in protocol()['blind_panel']:data.append(causal(m,cs[i],480+i))
    put(P/'blind.gz',data)
    return dict(n=len(data)*12,commit=sha(P/'freeze9.done'),digest=sha(P/'blind.gz'),peak=peak())
def getrow(i):
    return get(P/f'cf_{i//5*5}.gz')[i%5]
def score_fn(m,c,i,zs):
    if i<800:
        rows=cfrows(c,True)
        assert len(rows)==18 and len(c['groups']['counterfact_plus'])==8
        return compiled(m,rows)
    return measure_for(m,c,i,zs)
def evaluate9():
    fit_check()
    controls,plan=locked9()
    cs=cases();zs=read(Path('data/zsre_mend_eval.json'))
    hashes=[]
    spec=protocol()
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for off in range(0,1000,5):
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
                with np.load(P/f'trace_{480+i//20*20}.npz') as z:saved=z['features'][i%20]
                assert torch.equal(torch.tensor(saved,device='cuda'),ev[0].half())
                trial=score_fn(m,c,i,zs)
                a=trial()
                fast=guarded(m,cfrows(c,True),a) if i<800 else None
                row=dict(id=c['case_id'],before=a,events={},fast=False)
                if i<4:row['reference']=compiled(m,cfrows(c,False))()
                for tag in TAGS:
                    if tag!=canonical_tag(tag):continue
                    b=r['arms'][tag]
                    # Measure all proposals to separate ranking and action quality, even when abstaining.
                    with patch(m,action6(m,c,ev,b)) as delta:
                        if fast is None:after=trial()
                        elif tag==TAGS[0]:
                            after=trial()
                            if fast()!=after:fast=None
                            else:row['fast']=True
                        else:after=fast()
                        row['events'][tag]=dict(after=after,change=delta)
                        if i in spec['blind_panel']:
                            row['events'][tag]['trajectory']=trajectory(m,c)
                if i in spec['blind_panel']:row['initial']=trajectory(m,c)
                assert trial()==a
                if fast is not None:assert fast()==a
                block.append(row)
            put(path,block)
            hashes.append(sha(path))
            print('forced and selected scores',off+5,'of 1000',peak())
    return dict(files=hashes,lock=sha(P/'freeze9.done'),peak=peak())
def language9():
    fit_check()
    lock,plan=locked9()
    cs=cases();spec=protocol();zs=read(Path("data/zsre_mend_eval.json"))
    with GPUModels(controller=False) as m:
        model=activate(m);norms=layer_norms(m)
        todo=spec['generation']+list(range(1000,1050))
        for offset in range(0,len(todo),5):
            path=P/f'gen_{offset}.gz'
            if path.exists():
                assert [r['index'] for r in get(path)]==todo[offset:offset+5]
                continue
            block=[]
            for i in todo[offset:offset+5]:
                c=cs[i]
                ev=signals(m,c,norms)
                assert c['case_id']==plan[i]['id']
                if i<800:
                    prompts=[q[1] for q in cfrows(c,False)[:4]]
                    gold=[c['new']]
                elif i<1000:
                    item=zs[c['case_id']]
                    raw=[item['src'].rstrip(),item['rephrase'].rstrip()]
                    prompts=raw+['Question: '+p+'\nAnswer:' for p in raw]
                    gold=[c['new']]
                else:
                    prompts=[c['groups']['rewrite'][0][1]]+c['multi']['questions']
                    gold=[c['multi']['new_answer']]+c['multi']['new_answer_alias']
                def gen():return generate_text(m,[p.rstrip() for p in prompts],12)
                before=gen()
                events={}
                for tag in FIRST:
                    if tag!=canonical_tag(tag):
                        events[tag]=events[canonical_tag(tag)]
                        continue
                    with patch(m,action6(m,c,ev,plan[i]['arms'][tag])) as delta:
                        events[tag]=dict(text=gen(),change=delta)
                block.append(dict(index=i,id=c['case_id'],prompts=prompts,gold=gold,neighbors=[q[2].strip() for q in cfrows(c,False)[2:4]] if i<800 else [],before=before,events=events))
            put(path,block)
            print('generation',offset+5,'of',len(todo),peak())
    return dict(indices=todo,files=[sha(P/f'gen_{i}.gz') for i in range(0,len(todo),5)])
def mmlu9():
    from dwsp_locality_mmlu import prepare,score
    fit_check()
    _,plan=locked9();spec=protocol();cs=cases()
    general=mmlu_items()
    assert [r['id'] for r in general]==spec['mmlu']
    with GPUModels(controller=False) as m:
        model=activate(m);norms=layer_norms(m)
        batches,letters=prepare(m._tokenizer,general)
        base=score(model,batches,letters)
        after={}
        for i in spec['general']:
            checkpoint=P/f'mmlu_block_{i}.json'
            if checkpoint.exists():
                t=read(checkpoint)
                assert t['before']==base and t['lock']==sha(P/'freeze9.done') and t['id']==i and set(t['after'])==set(FIRST)
                after[i]=t['after']
                continue
            ev=signals(m,cs[i],norms)
            after[i]={}
            for tag in FIRST:
                if tag!=canonical_tag(tag):
                    after[i][tag]=after[i][canonical_tag(tag)]
                    continue
                with patch(m,action6(m,cs[i],ev,plan[i]['arms'][tag])) as change:
                    assert change==getrow(i)['events'][canonical_tag(tag)]['change']
                    after[i][tag]=score(model,batches,letters)
            assert score(model,batches,letters)==base
            save(checkpoint,dict(before=base,after=after[i],id=i,lock=sha(P/'freeze9.done')))
            print('MMLU-Pro saved',i,peak())
    return dict(ids=[r['id'] for r in general],gold=[r['gold'] for r in general],before=base,events=after,peak=peak())
def replay9():
    fit_check()
    _,ds=locked9()
    cs=cases();zs=read(Path('data/zsre_mend_eval.json'))
    out=[]
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for i in protocol()['replay']:
            c=cs[i];orig=getrow(i)
            trial=score_fn(m,c,i,zs)
            a=trial()
            ev=signals(m,c,norms)
            for tag in TAGS:
                t=orig['events'][canonical_tag(tag)]
                with patch(m,action6(m,c,ev,ds[i]['arms'][tag])) as change:
                    b=trial()
                    out.append(dict(index=i,tag=tag,before=a==orig['before'],after=b==t['after'],change=change==t['change']))
            assert a==trial()
    return dict(checks=out,peak=peak())

def transfer_check9():
    # Exploratory, after scoring. Verify every selected strict zsRE hit, with no
    # parameter changes. The generated text is a separate open-answer check.
    from milestone2_results import starts
    fit_check()
    _,plan=locked9()
    cs=cases()
    zs=read(Path('data/zsre_mend_eval.json'))
    hits=[]
    for i in range(800,1000):
        row=getrow(i)
        for tag in TAGS:
            e=row['events'][canonical_tag(tag)]
            if plan[i]['arms'][tag]['rank']>100:continue
            a,b=row['before'],e['after']
            if all(b[0]) and all(b[1]) and not all(a[1]) and all(not x or y for x,y in zip(a[2],b[2],strict=True)):
                hits.append((i,tag))
    records=[]
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for i,tag in hits:
            c=cs[i]
            item=zs[c['case_id']]
            prompts=[item['src'].rstrip(),item['rephrase'].rstrip(),item['loc'].rstrip()+'?']
            ev=signals(m,c,norms);a=plan[i]['arms'][tag]
            measure=score_fn(m,c,i,zs);row=getrow(i)
            initial=measure()
            def generate_one(q):return generate_text(m,[q],12)[0]
            before=list(map(generate_one,prompts))
            with patch(m,action6(m,c,ev,a)) as change:
                result=measure()
                after=list(map(generate_one,prompts))
            exact=initial==row['before'] and result==row['events'][canonical_tag(tag)]['after'] and change==row['events'][canonical_tag(tag)]['change']
            assert measure()==initial
            records.append(dict(index=i,id=c['case_id'],tag=tag,exact=exact,prompts=prompts,target=c['new'],before=before,after=after,matched=[starts(t,[c['new']]) for t in after[:2]],layer=change[0]['layer']))
    return dict(hits=records,peak=peak(),source=sha(P/'evaluate9.done'))

stages={k:globals()[k] for k in ['freeze9','blind9','evaluate9','language9','mmlu9','replay9','transfer_check9']}
