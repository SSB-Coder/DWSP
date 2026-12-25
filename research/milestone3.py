"""DWSP Milestone 3. Stages run serially via milestone3_guard.py only."""
from milestone2_eval import *
import milestone2 as m2, milestone2_policy as p2, milestone2_eval as e2
LAST=Path('runs/milestone2')
import milestone1 as m1
import phase16 as prev
from copy import deepcopy
from collections import defaultdict
Q=Path('runs/milestone1')
P=Path('runs/milestone3')
M=MODEL_DIR/'DWSP-d1-omni-600M-scorer'/'milestone3'
SEED=280335
SEEDS=[2101,2107,2111]
prev.P=P
prior_excluded=m2.excluded
def excluded():
    return prior_excluded()|{subject_key(x['subject']) for x in get(LAST/'decisions.gz')}
prev.excluded=excluded
def mmlu_items():
    sys.path.insert(0,'.cache/boolq-reader')
    import duckdb
    from collections import defaultdict
    d=defaultdict(list)
    old=set(read(LAST/'protocol.json')['mmlu']) | set(read(Q/"protocol.json")["mmlu"]) | set(read(OLD/'mmlu.json')['ids']) | set(read(HIST/'protocol.json')['mmlu'])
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
      versions=dict(A="Frozen M2 supervised d1",B="Frozen M2 random head",C="Fixed layer 0 neutral update, source margin ranks subjects",D="Frozen M2 numerical",E="Richer request",F="Action-conditioned preference",G="F plus online feedback",H="Randomized head counterpart of G"),
      collection="100 old train IDs x 20 actions plus 20 clean controls. Reuse 1600 previous observations. Separate true-action development checks. Expand collection only if insufficient paired variation (<20 subjects with both a strict success and failure).",
      primary="G minus H strict per 100 selected / 200 CF by each seed, 5000 paired subject bootstrap, harm and lost. Same subjects forced on all 200. Compare G to F as secondary. Mean over fixed seeds 2101,2107,2111. Fixed C once.",
      transfer="100 zsRE, 50 selected per version plus free cutoffs. CF+ all eight neighbors. First seed for MQuAKE 20, 24 forced CF generation subjects, MMLU-Pro 5 fresh per category repeated on 3 common edits. Full BoolQ validation via shared unmodified encoder, native head for bypass controls.",
      targets=dict(strict=40,harm=10,strict_auc=.75,harm_auc=.80,zs=15,mmlu_pp=-1,advantage="G minus H lower bound above zero"),
      resources="5 GiB scope, 0 swap, 79/69 C guard, sampled 12 MiB/stage and 48 MiB cumulative worker writes. Separate publication budget 40 MiB.",
      forced=random.Random(SEED+2).sample(range(200),24),general=random.Random(SEED+3).sample(range(200),3),
      train_panel=random.Random(SEED+4).sample(range(400),100),online_panel=random.Random(SEED+5).sample(range(400),96),
      val_panel=random.Random(SEED+6).sample(range(80),32))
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


def rich_context():
    import dwsp_locality_train as n
    n.progress=lambda *a,**k:None
    requests=[]
    for c in [dev(k,i) for k,num in [('train',400),('val',80)] for i in range(num)]+cases():
        prompt=c['groups']['rewrite'][0][1]
        requests.extend([(f"{c['subject']} · {c['relation']} · {prompt}",'Which subject and relation does this request concern?'),
            (f"{prompt} {c['old']}",'Is this the original association to replace?'),
            (f"{prompt} {c['new']}",'Should this answer hold when the question is rephrased?')])
    d=n.load_model()
    v=n.features(d,requests,'conditioning',batch_size=8)
    ctx=(v[:,1]-v[:,0]).float().view(800,3,1024)
    assert ctx.isfinite().all()
    # Store each request channel as a scaled int8 vector. Keep the original request at FP16.
    scale=ctx.abs().amax(-1,keepdim=True).clamp_min(1.e-6)/127
    path=P/'detail.safetensors'
    save_file({'values':(ctx/scale).round().to(torch.int8),'scale':scale},str(path))
    return dict(hash=sha(path),shape=list(ctx.shape))

if __name__=='__main__':
    scope=Path(os.environ['DWSP_SCOPE'])
    assert (scope/'memory.max').read_text().strip()==str(5*2**30) and (scope/'memory.swap.max').read_text().strip()=='0'
    stage=sys.argv[1]
    assert not (P/(stage+'.done')).exists()
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    print("START",stage)
    if stage in globals():fn=globals()[stage]
    else:
        import milestone3_train as trainer
        if hasattr(trainer,stage):fn=getattr(trainer,stage)
        else:
            import milestone3_test as tester
            fn=getattr(tester,stage)
    info=fn()
    save(P/(stage+'.done'),dict(**(info or {}),**({} if info and 'peak' in info else {'peak':peak()})))
    print('DONE',stage,peak())

