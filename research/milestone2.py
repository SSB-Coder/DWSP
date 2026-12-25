"""DWSP Milestone 2. Stages run serially via milestone2_guard.py only."""
from milestone1 import *
import milestone1 as m1
import phase16 as prev
from copy import deepcopy
from collections import defaultdict
Q=Path('runs/milestone1')
P=Path('runs/milestone2')
M=MODEL_DIR/'DWSP-d1-omni-600M-scorer'/'milestone2'
SEED=200627
SEEDS=[2101,2107,2111]
prev.P=P
prior_excluded=m1.excluded
def excluded():
    return prior_excluded()|{subject_key(x['subject']) for x in read(Q/'decisions.json')}
prev.excluded=excluded
def mmlu_items():
    sys.path.insert(0,'.cache/boolq-reader')
    import duckdb
    from collections import defaultdict
    d=defaultdict(list)
    old=set(read(Q/"protocol.json")["mmlu"]) | set(read(OLD/'mmlu.json')['ids']) | set(read(HIST/'protocol.json')['mmlu'])
    for id,cat,q,opts,gold in duckdb.sql("SELECT question_id, category, question, options, answer_index FROM 'data/mmlu_pro_test.parquet' ORDER BY question_id").fetchall():
        if id in old: continue
        options='\n'.join(f'{chr(65+j)}. {o}' for j,o in enumerate(opts))
        d[cat].append(dict(id=id,subject=cat,gold=gold,n=len(opts),text=f'Question: {q}\n{options}\nAnswer:'))
    rng=random.Random(SEED)
    assert len(d)==14
    return [v for cat in sorted(d) for v in rng.sample(d[cat],5)]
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
            tick(len(cfids),200)
            if len(cfids)==200:break
        for i,r in zs[:-6]:
            if subject_key(r['subject']) in banned or not r['answers'] or not r['loc_ans'].strip():continue
            new=r['answers'][0].strip(); old=(r.get('pred') or '').strip()
            if not old or old.casefold()==new.casefold():old=(r.get('alt') or '').strip()
            src=r['src'].rstrip()
            if not new or not old or enc(' '+old)[0]==enc(' '+new)[0] or src.casefold() in refs:continue
            if any(enc(p+' '+a)!=enc(p)+enc(' '+a) for p,a in [(src,new),(src,old),(r['rephrase'].rstrip(),new),(r['loc'].rstrip()+'?',r['loc_ans'].strip())]):continue
            if all(token_accuracy(m,src,' '+new,r['subject'])):continue
            banned.add(subject_key(r['subject']));zsids.append([i,old])
            tick(len(zsids),100)
            if len(zsids)==100:break
    assert len(cfids)==200 and len(zsids)==100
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
        if len(chosen)==20:break
    assert len(chosen)==20
    spec=dict(seed=SEED,seeds=SEEDS,hashes=hashes,mqhash=mq['sha'],mq=chosen,cf=cfids,zs=zsids,zrefs=[i for i,r in zs[-6:]],mmlu=mm,
      train=read(Q/'protocol.json')['train'],validation=read(Q/'protocol.json')['validation'],preflight=pre,
      primary='Fresh 200 CounterFact subjects. Each policy selects its own top half before evaluation. Strict = original wins, hidden paraphrase newly wins, zero previously correct hidden neighbors lost. Also count harmful edits and individual losses. Free decisions reported separately.',
      controls='Phase 20 matched native/random heads, aligned/absent/shuffled request, rotated evidence and numerical-only model. Common training panels, three seeds. Phase 21 richer features from the same unedited signals.',
      objectives='Phase 22 predict source, paraphrase, harm, severity, strict confidence. Phase 23 adaptive direct editing, including matrix and feature selection. Phase 24 compare supervised, offline bandit, online bandit and preservation objective. Locked choice by validation only.',
      transfer='Phase 25 100 unseen zsRE questions, 50 matched. CounterFact+ prefixed neighbors, greedy decoding sample, 20 single-edit MQuAKE v2 cases, complete BoolQ validation and 5 unused questions per MMLU-Pro category after isolated edits.',
      baselines='Phase 26 frozen previous direct F, gradient fine tuning, LoRA, compatible published methods or clearly identified adaptations. Match subjects on baseline panel.',
      inference='Phase 27 paired subject bootstrap 5000 resamples. Three fixed training seeds. Targets 40/100 strict, at most 10 harmful, 15/50 strict zsRE and at most one percentage point MMLU-Pro degradation. No test-driven tuning.')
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
    assert len(a)==320
    return a
prev.testcases=cases
def context():return prev.context()
def gather():
    fit_check()
    items=cases()
    with GPUModels(controller=False) as m:
        activate(m); norms=layer_norms(m)
        for k in range(0,len(items),20):
            dest=P/f'features_{k}.gz'
            if dest.exists():continue
            rows=[]
            for c in items[k:k+20]:
                ev=signals(m,c,norms)
                rows.append(dict(id=c['case_id'],feat=ev[0].cpu().tolist()))
            put(dest,rows)
            tick(k+20,len(items))
    return dict(peak=peak(),subjects=len(items))

if __name__=='__main__':
    memory=Path(os.environ['DWSP_SCOPE'])
    assert (memory/'memory.max').read_text().strip()==str(5*2**30) and (memory/'memory.swap.max').read_text().strip()=='0'
    assert not (P/(sys.argv[1]+'.done')).exists()
    stage=sys.argv[1]
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    print("START",stage)
    import milestone2_policy as policy
    if stage in ('register','context','gather'):info=globals()[stage]()
    elif hasattr(policy,stage):info=getattr(policy,stage)()
    else:
        import milestone2_eval as testing
        info=getattr(testing,stage)()
    save(P/(stage+'.done'),info or {})
    print("DONE",stage,peak())

