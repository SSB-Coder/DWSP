"""DWSP Milestone 6. Stages run serially via milestone6_guard.py only."""
from milestone5_test import *
import milestone5 as m5, milestone5_policy as p5
FIVE=Path('runs/milestone5')
import milestone4 as m4, milestone4_policy as p4
PAST=Path('runs/milestone4')
import milestone3 as m3, milestone3_policy as p3, milestone3_train as t3
PRE=Path('runs/milestone3')
import milestone2 as m2, milestone2_policy as p2, milestone2_eval as e2
LAST=Path('runs/milestone2')
import milestone1 as m1
import phase16 as prev
from copy import deepcopy
from collections import defaultdict
Q=Path('runs/milestone1')
P=Path('runs/milestone6')
M=MODEL_DIR/'DWSP-d1-omni-600M-scorer'/'milestone6'
SEED=580065
SEEDS=[2101,2107,2111]
prev.P=P
prior_excluded=m5.excluded
def excluded():
    return prior_excluded()|{subject_key(x['subject']) for x in get(FIVE/'actions.gz')[:320]}
prev.excluded=excluded
def mmlu_items():
    sys.path.insert(0,'.cache/boolq-reader')
    import duckdb
    from collections import defaultdict
    d=defaultdict(list)
    old=set(read(FIVE/'protocol.json')['mmlu'])|set(read(PAST/'protocol.json')['mmlu'])|set(read(PRE/'protocol.json')['mmlu'])|set(read(LAST/'protocol.json')['mmlu']) | set(read(Q/"protocol.json")["mmlu"]) | set(read(OLD/'mmlu.json')['ids']) | set(read(HIST/'protocol.json')['mmlu'])
    for id,cat,q,opts,gold in duckdb.sql("SELECT question_id, category, question, options, answer_index FROM 'data/mmlu_pro_test.parquet' ORDER BY question_id").fetchall():
        if id in old: continue
        options='\n'.join(f'{chr(65+j)}. {o}' for j,o in enumerate(opts))
        d[cat].append(dict(id=id,subject=cat,gold=gold,n=len(opts),text=f'Question: {q}\n{options}\nAnswer:'))
    rng=random.Random(SEED)
    assert len(d)==14
    return [v for cat in sorted(d) for v in rng.sample(d[cat],10)]
def register():
    from dwsp_benchmark_retest import token_accuracy
    pre=fit_check()
    files=['counterfact.json','zsre_mend_eval.json','boolq_validation.parquet','mmlu_pro_test.parquet']
    hashes={f:sha(Path('data')/f) for f in files}
    assert hashes[files[0]]==read(OLD/'protocol.json')['dataset']
    assert hashes[files[1]]==read(Path('runs/counterfact-ranked-20261213T165909Z/zsre_transfer_results.json'))['sha256']
    assert hashes[files[2]]==read(Path('runs/locality-20261214/boolq.json'))['source_sha256']
    assert hashes[files[3]]=='0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8'
    mm=[r['id'] for r in mmlu_items()]
    banned=excluded()
    refs={p.strip().casefold() for group in ('train','val','test','zs') for f in (OLD/group).glob('*.json') for p in read(f).get('reference_prompts',[])}
    rng=random.Random(SEED)
    data=read(Path('data/counterfact.json'));rng.shuffle(data)
    zs=list(enumerate(read(Path('data/zsre_mend_eval.json')))); rng.shuffle(zs)
    cfids=[];zsids=[]
    with GPUModels(controller=False) as m:
        activate(m)
        tok=m._tokenizer
        enc=lambda s:tok.encode(s,add_special_tokens=False)
        for r in data:
            try:sub,g=prompt_groups(r)
            except (KeyError,ValueError):continue
            if subject_key(sub) in banned or g['rewrite'][0][1].casefold() in refs:continue
            if len(g['blind_neighbors'])!=8 or len(g['blind_paraphrases'])!=1:continue
            if {q[1] for k in ('seen_neighbors','rewrite','seen_paraphrase') for q in g[k]} & {q[1] for k in ('blind_paraphrases','blind_neighbors') for q in g[k]}:continue
            if any(enc(p+t)!=enc(p)+enc(t) for grp in g.values() for _,p,a,b in grp for t in (a,b)):continue
            if enc(g['rewrite'][0][2])[0]==enc(g['rewrite'][0][3])[0]:continue
            if m.score(g['rewrite'])[0]['correct']:continue
            banned.add(subject_key(sub));cfids.append(r['case_id'])
            tick(len(cfids),400)
            if len(cfids)==400:break
        for i,r in zs[:-6]:
            if subject_key(r['subject']) in banned or not r['answers'] or not r['loc_ans'].strip():continue
            new=r['answers'][0].strip(); old=(r.get('pred') or '').strip()
            if not old or old.casefold()==new.casefold():old=(r.get('alt') or '').strip()
            src=r['src'].rstrip()
            if not new or not old or enc(' '+old)[0]==enc(' '+new)[0] or src.casefold() in refs:continue
            if any(enc(p+' '+a)!=enc(p)+enc(' '+a) for p,a in [(src,new),(src,old),(r['rephrase'].rstrip(),new),(r['loc'].rstrip()+'?',r['loc_ans'].strip())]):continue
            if all(token_accuracy(m,src,' '+new,r['subject'])):continue
            banned.add(subject_key(r['subject']));zsids.append([i,old])
            tick(len(zsids),200)
            if len(zsids)==200:break
    assert len(cfids)==400 and len(zsids)==200
    mq=get(Path('data/mquake_v2.json.gz'))
    assert mq['sha']=='f82091cbb668cef8f2537f79f1768af1840184450b347ff8c344336090ddc71e'
    pool=mq['cases'];rng.shuffle(pool)
    chosen=[]
    for row in pool:
        if len(row['requested_rewrite'])!=1 or len(row['questions'])!=3:continue
        edit=row['requested_rewrite'][0]
        if subject_key(edit['subject']) in banned:continue
        if row['answer']==row['new_answer']:continue
        chosen.append(row['case_id']);banned.add(subject_key(edit['subject']))
        if len(chosen)==50:break
    assert len(chosen)==50
    spec=dict(seed=SEED,seeds=SEEDS,hashes=hashes,mqhash=mq['sha'],mq=chosen,cf=cfids,zs=zsids,zrefs=[i for i,r in zs[-6:]],mmlu=mm,
      train=read(Q/'protocol.json')['train'],validation=read(Q/'protocol.json')['validation'],preflight=pre,
      versions=dict(A='M4 activations',B='M5 graph d1',C='Fixed layer zero',D='M5 graph random',E='Expanded d1',F='Expanded random',G='Full d1 head',H='Full random head',I='Dynamic graph',J='Outcome prediction',K='Sparse groups',L='Direct rank one',M='Combined d1',N='Combined random'),
      primary="M minus N strict rate, select top 200 of 400 each, average across three seeds before 5000 paired subject bootstrap draws. Secondary comparisons A, B and C. No retuning on outcomes.",
      splits="400 historical training + 20 clean, 80 validation + 20 clean, new case subjects excluded from earlier panels. BoolQ reused.",
      training="E-H static graph, I dynamic, J explicit outcome objectives, K sparse, L direct factor coefficients, M/N dynamic and sparse with feedback. Three seeds except deterministic C. 256 training requests for feedback per seed if feasible. No saving large optimizer or full head states.",
      blind="40 CF subjects x 12 hidden interventions, 50 common subjects for forced controls M with static or permuted dynamic wiring, no graph and before feedback. Freeze before test outcomes.",
      transfer="zsRE first answer, raw prompt teacher forcing as in M5, 100/200 selected. CF+ eight prefixed neighbors. First seed 50 CF + 50 MQuAKE greedy, 140 MMLU-Pro questions on 3 edits. BoolQ validation 3270 where applicable.",
      targets=dict(strict=30,harm=15,lost=20,strict_auc=.8,harm_auc=.8,zs=20,causal_rho=.70,final_rho=.60,advantage="M minus N lower bound above zero"),
      resources="5 GiB host worker, no worker swap. Pause 79 resume 69 C. Monitor abort on guard death. 12 MiB/stage and 48 MiB cumulative sampled experiment writes. Single publication.",
      forced=random.Random(SEED+2).sample(range(400),50),general=random.Random(SEED+3).sample(range(400),3),
      train_panel=read(PAST/"protocol.json")["train_panel"],online_panel=random.Random(SEED+5).sample(range(400),256),
      val_panel=list(range(80)),blind_panel=random.Random(SEED+7).sample(range(400),40))
    save(P/'protocol.json',spec)
    return dict(sha=sha(P/'protocol.json'),peak=peak())
def cases():
    a=testcases()
    pr=protocol()
    data={r['case_id']:r for r in get(Path('data/mquake_v2.json.gz'))['cases']}
    for i in pr['mq']:
        item=data[i];q=item['requested_rewrite'][0]
        s=q['subject'];prompt=q['prompt'].format(s)
        new=q['target_new']['str'];old=q['target_true']['str']
        row=('source',prompt,' '+new,' '+old)
        a.append(dict(case_id=i,subject=s,old=old,new=new,relation=q['relation_id'],reference_prompts=a[-1]['reference_prompts'],
               groups=dict(rewrite=[row],seen_paraphrase=[],seen_neighbors=[]),multi=item))
    assert len(a)==650
    return a
prev.testcases=cases

def allcases():
    base=[dev(k,i) for k,num in [('train',400),('val',80)] for i in range(num)]
    clean=[]
    for k in ('train','val'):
        sel=[]
        for i in range(400 if k=='train' else 80):
            o=get(Q/f'signals/{i+(400 if k=="val" else 0)}.gz')
            if max(o['before'][:2])<-.25:
                sel.append(swapped(dev(k,i)))
                if len(sel)==20:break
        assert len(sel)==20
        clean+=sel
    return base+cases()+clean
def requests6():
    import dwsp_locality_train as n
    n.progress=lambda *a,**k:None
    data=cases();req=[]
    for c in data:
        prompt=c['groups']['rewrite'][0][1]
        context=f"Knowledge edit for {c['subject']}. Relation {c['relation']}. Original: {prompt} {c['old']}. Requested: {prompt} {c['new']}."
        req.extend([(context,"Should this fact change apply to a new wording without affecting related subjects?"),
              (f"{c['subject']} · {c['relation']} · {prompt}",'Which subject and relation does this request concern?'),
              (f"{prompt} {c['old']}",'Is this the original association to replace?'),
              (f"{prompt} {c['new']}",'Should this answer hold when the question is rephrased?')])
    d=n.load_model();v=n.features(d,req,'requests',batch_size=8)
    ctx=(v[:,1]-v[:,0]).float().view(len(data),4,1024)
    x=ctx[:,1:]
    scale=x.abs().amax(-1,keepdim=True).clamp_min(1.e-6)/127
    path=P/'requests.safetensors'
    save_file({'main':ctx[:,0].half().contiguous(),'values':(x/scale).round().to(torch.int8),'scale':scale},str(path))
    return dict(hash=sha(path),shape=list(ctx.shape))



def audit6():
    from dwsp_benchmark_retest import token_accuracy
    fit_check()
    cs=cases()
    assert len(set(subject_key(c['subject']) for c in cs))==650
    zs=read(Path("data/zsre_mend_eval.json"))
    results=[]
    with GPUModels(controller=False) as m:
        activate(m)
        for c in cs[400:420]:
            r=zs[c['case_id']]
            a=measure_for(m,c,400,zs)()
            q=[r['src'].rstrip(),r['rephrase'].rstrip(),r['loc'].rstrip()+'?']
            target=[' '+c['new']]*2+[' '+r['loc_ans'].strip()]
            b=[compiled(m,[('target',p,t)])()[0] for p,t in zip(q,target)]
            check=token_accuracy(m,q[0],target[0],c['subject'])
            assert all(m._tokenizer.encode(p+t,add_special_tokens=False)==m._tokenizer.encode(p,add_special_tokens=False)+m._tokenizer.encode(t,add_special_tokens=False) for p,t in zip(q,target))
            raw=generate_text(m,q[:2],8)
            fmt=generate_text(m,["Question: "+p+"\nAnswer:" for p in q[:2]],8)
            results.append(dict(id=c['case_id'],batched=a,single=b,independent=check,raw=raw,qa=fmt,target=target[0]))
    return dict(rows=results)

def fine6(ev):
    # Unmodified Qwen. Source / subject, reference energy and signed overlap.
    _,t,h,guard,norm=ev
    a=t[:,0].reshape(24,32,-1)
    b=t[:,2].reshape_as(a)
    r=guard.mean(1).reshape_as(a)
    z=torch.stack([a.norm(dim=-1),b.norm(dim=-1),r.norm(dim=-1),F.cosine_similarity(a,r,dim=-1)],-1)
    return (z*127).round().clamp(-127,127).to(torch.int8).cpu().numpy()
def capture6():
    start,stop=480,1130
    fit_check()
    data=allcases()
    with GPUModels(controller=False) as m:
        activate(m);w=weights(m);norms=layer_norms(m)
        for i in range(start,stop,20):
            dest=P/f'trace_{i}.npz'
            if dest.exists():continue
            raw=[];summary=[];meta=[];fine=[]
            for j,c in enumerate(data[i:min(i+20,stop)],i):
                t,q=trace(m,c,w,j<20)
                raw.append(t);meta.append(q)
                ev=signals(m,c,norms);summary.append(ev[0].cpu().half().numpy());fine.append(fine6(ev))
            tmp=dest.with_suffix('.partial')
            with tmp.open('wb') as f:
                np.savez_compressed(f,fine=np.stack(fine),t=np.stack(raw),features=np.asarray(summary),meta=np.frombuffer(gzip.compress(json.dumps(meta,separators=(',',':')).encode(),mtime=0),dtype=np.uint8))
            tmp.replace(dest)
            print('traces',min(i+20,stop),'of',stop,'peak',peak(),'bytes',dest.stat().st_size)
    return dict(peak=peak(),hashes=[sha(P/f'trace_{i}.npz') for i in range(start,stop,20)])
if __name__=='__main__':
    scope=Path(os.environ['DWSP_SCOPE'])
    assert (scope/'memory.max').read_text().strip()==str(5*2**30) and (scope/'memory.swap.max').read_text().strip()=='0'
    stage=sys.argv[1]
    assert not (P/(stage+'.done')).exists()
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    print("START",stage)
    if stage=="develop6":
        from milestone6_collect import develop6 as fn
    elif stage in globals():fn=globals()[stage]
    else:
        import milestone6_policy as trainer
        if hasattr(trainer,stage):fn=getattr(trainer,stage)
        else:
            import milestone6_test as tester
            fn=getattr(tester,stage)
    info=fn()
    save(P/(stage+'.done'),dict(**(info or {}),**({} if info and 'peak' in info else {'peak':peak()})))
    print('DONE',stage,peak())


