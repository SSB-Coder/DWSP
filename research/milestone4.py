"""DWSP Milestone 4. Stages run serially via milestone4_guard.py only."""
from milestone3_test import *
import milestone3 as m3, milestone3_policy as p3, milestone3_train as t3
PRE=Path('runs/milestone3')
import milestone2 as m2, milestone2_policy as p2, milestone2_eval as e2
LAST=Path('runs/milestone2')
import milestone1 as m1
import phase16 as prev
from copy import deepcopy
from collections import defaultdict
Q=Path('runs/milestone1')
P=Path('runs/milestone4')
M=MODEL_DIR/'DWSP-d1-omni-600M-scorer'/'milestone4'
SEED=360045
SEEDS=[2101,2107,2111]
prev.P=P
prior_excluded=m3.excluded
def excluded():
    return prior_excluded()|{subject_key(x['subject']) for x in get(PRE/'actions.gz')[:320]}
prev.excluded=excluded
def mmlu_items():
    sys.path.insert(0,'.cache/boolq-reader')
    import duckdb
    from collections import defaultdict
    d=defaultdict(list)
    old=set(read(PRE/'protocol.json')['mmlu'])|set(read(LAST/'protocol.json')['mmlu']) | set(read(Q/"protocol.json")["mmlu"]) | set(read(OLD/'mmlu.json')['ids']) | set(read(HIST/'protocol.json')['mmlu'])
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
      versions=dict(A='M3 pretrained G',B='M3 random H',C='Layer 0 / margin',D='Numerical + full trace',E='d1 + activations',F='d1 + activations and lens',G='d1 + full trace',H='G + intervention labels',I='H + feedback',J='Random head matched to I'),
      primary="Strict I minus J on top 100 of 200 CF, paired 5000 subject bootstrap, average seeds. I minus A, C and G secondary. Harm, lost neighbors, all subjects forced, calibrated cutoff. Equal observed harm up to 10 as a descriptive frontier only.",
      splits="Train 400 historical subjects, validation 80. Add 20 clean train and 20 clean validation reverse requests. Pilot first 20 train. No test outcomes during training. 24 layers x 6 positions x 32 int8 features plus the existing 52. Stages run serially.",
      training="1200 interventions over 100 training subjects, 1000 new edit trials, 4176 historical actions. Predict first-token preference from truncated prompt traces, no future or gradient features. Causal training supervision for H/I/J. RL 64 steps per seed per arm. New test actions and intervention forecasts locked before scoring.",
      blind="40 unseen CF subjects times 12 interventions. Predict absolute first-token margin change and measure mean within-subject rank correlation. 200 held-out CF for partial decoding, randomized orientation of old and requested tokens.",
      transfer="100 fresh zsRE 50 selected, CF+ eight prefixed neighbors, 50 shared CF and 20 MQuAKE single-edit greedy cases, 70 fresh MMLU-Pro questions x three common edits, full BoolQ validation where applicable. Secondary tests first seed.",
      targets=dict(strict=40,harm=10,lost=15,strict_auc=.75,harm_auc=.8,zs=15,mmlu_pp=-1,behavior_auc=.80,causal_rho=.50,advantage="I minus J lower bound above zero"),
      resources="5 GiB worker scope, zero swap, pause 79 resume 69 C. Sample 12 MiB/stage and 48 MiB cumulative guard. 48 MiB publication.",
      forced=random.Random(SEED+2).sample(range(200),50),general=random.Random(SEED+3).sample(range(200),3),
      train_panel=random.Random(SEED+4).sample(range(400),100),online_panel=random.Random(SEED+5).sample(range(400),64),
      val_panel=list(range(80)),blind_panel=random.Random(SEED+7).sample(range(200),40))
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
def requests4():
    import dwsp_locality_train as n
    n.progress=lambda *a,**k:None
    data=allcases()[480:];req=[]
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


if __name__=='__main__':
    scope=Path(os.environ['DWSP_SCOPE'])
    assert (scope/'memory.max').read_text().strip()==str(5*2**30) and (scope/'memory.swap.max').read_text().strip()=='0'
    stage=sys.argv[1]
    assert not (P/(stage+'.done')).exists()
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    print("START",stage)
    if stage in globals():fn=globals()[stage]
    else:
        import milestone4_trace as trainer
        if hasattr(trainer,stage):fn=getattr(trainer,stage)
        else:
            import milestone4_test as tester
            fn=getattr(tester,stage)
    info=fn()
    save(P/(stage+'.done'),dict(**(info or {}),**({} if info and 'peak' in info else {'peak':peak()})))
    print('DONE',stage,peak())

