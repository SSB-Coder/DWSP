"""Milestone 9. Fresh panel with disjoint subjects and MMLU-Pro IDs."""
from milestone6_policy import *
import milestone6 as m6
import milestone6_policy as policy6
SIX=Path('runs/milestone6')
EIGHT=Path('runs/milestone8')
P=Path('runs/milestone9')
SEED=820086
SEVEN=Path('runs/milestone7')
prev.P=P
def excluded():
    banned=m6.excluded()
    cf={r['case_id']:r['requested_rewrite']['subject'] for r in read(Path('data/counterfact.json'))}
    zs=read(Path('data/zsre_mend_eval.json'))
    mq={r['case_id']:r['requested_rewrite'][0]['subject'] for r in get(Path('data/mquake_v2.json.gz'))['cases']}
    for path in [EIGHT,SEVEN,SIX,FIVE,PAST,PRE,LAST,Q]:
        s=read(path/'protocol.json')
        banned.update(subject_key(cf[i]) for i in s.get('cf',[]))
        banned.update(subject_key(zs[i]['subject']) for i,_ in s.get('zs',[]))
        banned.update(subject_key(mq[i]) for i in s.get('mq',[]))
    return banned
prev.excluded=excluded
VERS='AEFG'
TAGS=[k+str(s) for k in VERS for s in SEEDS]
FIRST=[k+str(SEEDS[0]) for k in VERS]
def mmlu_items():
    sys.path.insert(0,'.cache/boolq-reader')
    import duckdb
    from collections import defaultdict
    d=defaultdict(list)
    old=set(read(EIGHT/'protocol.json')['mmlu'])|set(read(SEVEN/'protocol.json')['mmlu'])|set(read(SIX/'protocol.json')['mmlu'])|set(read(FIVE/'protocol.json')['mmlu'])|set(read(PAST/'protocol.json')['mmlu'])|set(read(PRE/'protocol.json')['mmlu'])|set(read(LAST/'protocol.json')['mmlu']) | set(read(Q/"protocol.json")["mmlu"]) | set(read(OLD/'mmlu.json')['ids']) | set(read(HIST/'protocol.json')['mmlu'])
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
            tick(len(cfids),800)
            if len(cfids)==800:break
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
    assert len(cfids)==800 and len(zsids)==200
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
      versions={k:read(EIGHT/'protocol.json')['versions'][k] for k in VERS},
      primary="F minus G strict successes per 100 selected edits. Top 400/800 CounterFact per arm and seed, skips unchanged, average the 3 seeds within each subject. Paired subject percentile bootstrap conditional on the locked ranks and seeds, 20000 draws, numpy default_rng(820086). Two-sided 95% CI, advantage only if lower bound above zero. All other contrasts descriptive.",
      power=dict(planning='M8 paired SD scaled to 100 selected. Normal approximation, no interim test or optional stopping.',alpha=.05,power=.8,sd=41.55130228,effect=5,n=800),
      training="Rebuild M8 A, E, F and G as specified in milestone8_train.py, same seeds, M7 training and M8 dose data, no tuning. All use frozen d1-Omni encoder. G randomizes the trained head initialization only. Qwen3.5-2B-Base, temporary rank-one updates as in M8.",
      splits=read(EIGHT/'protocol.json')['splits'],
      calibration="As in M8. A unchanged, EFG calibrated for strict, harm, lost fraction on 40 original validation cases and thresholded on 60 additional validation examples. Decisions and ranks frozen before test.",
      transfer="Top 100/200 zsRE. First seed on 100 forced CF generation and 50 MQuAKE. 140 MMLU-Pro questions under three forced CF patches. Full BoolQ validation, both shared base heads.",
      resources="5 GiB, no worker swap. Pace 73, pause 78, resume 69, abort 80. Compact blocks. Sampled worker write thresholds 12 MiB per stage and 48 cumulative.",
      comparison=random.Random(SEED+8).sample(range(800),200),
      editors="Forced edits on same 200 CF subjects. M2 FT and rank-4 LoRA and local rankOne and distributed approximations, no gradientMap or nullSpace. Same CF and CF+ prompts and strict rule as controllers. Report all three seeds averaged for controllers. No official implementation claim.",
      replay=list(range(0,1000,50)),verification="Independent Qwen reload with standard scorer. All arms and seeds. Exact before/after values, changes and restored scores. Verify decision hashes and recalculate outcomes offline.",
      dose=read(EIGHT/'protocol.json')['dose'],dose_hash=sha(EIGHT/'dose8.done'),
      previous_lock=sha(EIGHT/'freeze8.done'),previous_book=sha(Path('DWSP_master.ipynb')),
      general=random.Random(SEED+3).sample(range(800),3),generation=random.Random(SEED+4).sample(range(800),100),
      train_panel=read(PAST/'protocol.json')['train_panel'],online_panel=read(SIX/'protocol.json')['online_panel'],
      val_panel=list(range(80)),blind_panel=random.Random(SEED+7).sample(range(800),40))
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
    assert len(a)==1050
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
def requests9():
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



def capture9():
    start,stop=480,1530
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
    root=Path(os.environ['DWSP_NINE'])
    assert (root/'memory.max').read_text().strip()==str(5*2**30) and (root/'memory.swap.max').read_text().strip()=='0'
    stage=sys.argv[1]
    assert not (P/(stage+'.done')).exists()
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    print('START',stage)
    if stage in ['register','requests9','capture9']:fn=globals()[stage]
    elif stage=='baselines9':
        from milestone9_baselines import baselines9 as fn
    else:
        import milestone9_train as tr
        if stage in tr.stages:fn=tr.stages[stage]
        else:
            import milestone9_eval as ev
            fn=ev.stages[stage]
    info=fn()
    save(P/(stage+'.done'),dict(info,peak=peak()))
    print('DONE',stage,peak())
