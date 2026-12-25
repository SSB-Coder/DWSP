"""Milestone 8. Fresh panel with disjoint subjects and MMLU-Pro IDs."""
from milestone6_policy import *
import milestone6 as m6
import milestone6_policy as policy6
SIX=Path('runs/milestone6')
P=Path('runs/milestone8')
SEED=740081
SEVEN=Path('runs/milestone7')
prev.P=P
def excluded():
    banned=m6.excluded()
    cf={r['case_id']:r['requested_rewrite']['subject'] for r in read(Path('data/counterfact.json'))}
    zs=read(Path('data/zsre_mend_eval.json'))
    mq={r['case_id']:r['requested_rewrite'][0]['subject'] for r in get(Path('data/mquake_v2.json.gz'))['cases']}
    for path in [SEVEN,SIX,FIVE,PAST,PRE,LAST,Q]:
        s=read(path/'protocol.json')
        banned.update(subject_key(cf[i]) for i in s.get('cf',[]))
        banned.update(subject_key(zs[i]['subject']) for i,_ in s.get('zs',[]))
        banned.update(subject_key(mq[i]) for i in s.get('mq',[]))
    return banned
prev.excluded=excluded
VERS='ABCDEFG'
TAGS=[k+str(s) for k in VERS for s in SEEDS]
FIRST=[k+str(SEEDS[0]) for k in VERS]
def mmlu_items():
    sys.path.insert(0,'.cache/boolq-reader')
    import duckdb
    from collections import defaultdict
    d=defaultdict(list)
    old=set(read(SEVEN/'protocol.json')['mmlu'])|set(read(SIX/'protocol.json')['mmlu'])|set(read(FIVE/'protocol.json')['mmlu'])|set(read(PAST/'protocol.json')['mmlu'])|set(read(PRE/'protocol.json')['mmlu'])|set(read(LAST/'protocol.json')['mmlu']) | set(read(Q/"protocol.json")["mmlu"]) | set(read(OLD/'mmlu.json')['ids']) | set(read(HIST/'protocol.json')['mmlu'])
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
      versions=dict(A='M7 G rebuilt',B='M7 H rebuilt',C='Success calibration',D='Harm and loss calibration',E='Paired strengths + joint calibration',F='E + generated-answer training',G='F with random-initialized trained head'),
      primary="F minus G strict successes per 100 selected edits. Top 200/400 CounterFact and 100/200 zsRE per arm, three paired seeds. Paired subject bootstrap after averaging seeds, 5000 draws. No post-test tuning.",
      training="Rebuild M7 contrastive sparse M and N per seed. All use the same frozen d1 request encoder. A and B are M7 G/H. C/D keep A actions and recalibrate one risk family. E/F/G add contrastive paired training across three strengths on 160 training requests. F/G also train on real greedy generation for source, rephrase and neighbors. Two further differentiable revision steps for each base proposal. Reuse exact outcomes of identical actions.",
      splits="400 prior train plus 20 clean. First 40 validation subjects for regularized recalibration only, remaining 40 plus 20 clean for thresholds. Fit no mapping on hidden test outcomes. Held-out subjects disjoint from prior test panels, BoolQ reused.",
      calibration="Regularized logistic recalibration on each arm's initial validation subset for strict (C,E,F,G) or harm and lost fraction (D,E,F,G). Rerank after calibration with expected-utility adjustment and a probability uncertainty penalty on E/F/G. No change to test action after decision lock.",
      blind="40 hidden CounterFact subjects, 12 interventions and four trajectory layers.",
      transfer="First seed on 100 randomly selected CF generation cases and 50 MQuAKE cases, all seven. 140 MMLU-Pro questions per each of three forced CF edits. 3270 BoolQ validation items for each shared d1 head.",
      generation_target="At least 10/100 forced CF cases satisfying strict preference and both target answer prefixes after editing, absent as a pair before, first seed F. Compare F vs E and G descriptively. Report generated neighbor losses separately.",
      resources="5 GiB, no worker swap. Pace 73, pause 78, resume 69. Save compact independent blocks. 12 MiB worker limit per stage.",
      targets=dict(read(SIX/'protocol.json')['targets'],advantage='F minus G 95% lower bound above zero',generated=10),
      dose=random.Random(SEED+9).sample(read(SIX/'protocol.json')['online_panel'],160),
      previous_lock=sha(SEVEN/'freeze7.done'),previous_book=sha(Path('DWSP_master.ipynb')),
      general=random.Random(SEED+3).sample(range(400),3),generation=random.Random(SEED+4).sample(range(400),100),
      train_panel=read(PAST/'protocol.json')['train_panel'],online_panel=read(SIX/'protocol.json')['online_panel'],
      val_panel=list(range(80)),blind_panel=random.Random(SEED+7).sample(range(400),40))
    assert set(cfids).isdisjoint(spec['train']+spec['validation'])
    assert len(set(mm))==140 and set(spec['dose'])<=set(spec['online_panel'])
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
def requests8():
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



def capture8():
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
    root=Path(os.environ['DWSP_EIGHT'])
    assert (root/'memory.max').read_text().strip()==str(5*2**30) and (root/'memory.swap.max').read_text().strip()=='0'
    stage=sys.argv[1]
    assert not (P/(stage+'.done')).exists()
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    print('START',stage)
    if stage in ['register','requests8','capture8']:fn=globals()[stage]
    elif stage=='dose8':
        from milestone8_dose import dose8 as fn
    else:
        import milestone8_train as tr
        if stage in tr.stages:fn=tr.stages[stage]
        else:
            import milestone8_eval as ev
            fn=ev.stages[stage]
    info=fn()
    save(P/(stage+'.done'),dict(info,peak=peak()))
    print('DONE',stage,peak())
