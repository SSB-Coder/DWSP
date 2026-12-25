"""Phase 16. Frozen Qwen, separate d1 encoder, factorized learned updates."""
from pathlib import Path
import sys,os,random,json,math,hashlib,time
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]="1"
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file,load_file
from dwsp_models import GPUModels,MODEL_DIR
from dwsp_collect import fit_check
from dwsp_cf_editor import encode_prompt,applied_edit
from dwsp_cf_experiment import subject_key,prompt_groups,prior_subjects
P=Path('runs/phase16')
OLD=Path('runs/phase15')
M=MODEL_DIR/'DWSP-d1-omni-600M-scorer'/'phase16'
SEED=160413
NAMES='ABCDEF'
def read(p):return json.loads(p.read_text())
def save(p,x):
    a=p.with_suffix('.partial')
    a.write_text(json.dumps(x,separators=(',',':'),allow_nan=False))
    a.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dev(kind,i):return read(OLD/kind/f'{i:04}.json')
def peak():return int(torch.cuda.max_memory_allocated()/2**20)
def batch(m,prompts):
    tok=m._tokenizer
    ids=[tok.encode(p,add_special_tokens=False) for p in prompts]
    w=max(map(len,ids))
    x=torch.tensor([r+[tok.pad_token_id]*(w-len(r)) for r in ids],device='cuda')
    last=torch.tensor([len(r)-1 for r in ids],device='cuda')
    return x,(torch.arange(w,device='cuda')[None]<=last[:,None]).long(),last
def observations(m,c):
    # Vectors at the subject and prediction positions only. No hidden prompts.
    g=c['groups']
    target=g['rewrite']+g['seen_paraphrase']
    if len(target)==1: target=target*2
    guards=g['seen_neighbors'][:2] if g.get('seen_neighbors') else [[None,p] for p in c['reference_prompts'][:2]]
    prompts=[r[1] for r in target+guards]
    x,mask,last=batch(m,prompts)
    sp=[encode_prompt(m._tokenizer,s,c['subject'])['subject'] for s in prompts[:2]]
    pos=torch.tensor(sp,device='cuda')
    a=torch.arange(4,device='cuda')
    inds=(torch.cat([a,a[:2]]),torch.cat([last,pos]))
    xs=[]; ys=[]
    def capture(mod,args,out):
        xs.append(args[0].detach()[inds].float())
        if not out.requires_grad: out.requires_grad_(True)
        ys.append(out)
        return out
    taps=[l.mlp.down_proj.register_forward_hook(capture) for l in m.layers()]
    try:
        logits=m._model(input_ids=x,attention_mask=mask,use_cache=False,logits_to_keep=last.unique(sorted=True)).logits
        z=logits[a[:2],torch.searchsorted(last.unique(sorted=True),last[:2])].float()
        ids=[m._tokenizer.encode(t,add_special_tokens=False)[0] for t in target[0][2:4]]
        value=z[:,ids[0]]-z[:,ids[1]]
        objective=z.log_softmax(-1)[:,ids[0]].sum()
        gr=torch.autograd.grad(objective,ys)
        grad=torch.stack([v[inds].float() for v in gr])[:,[0,1,4,5]]
        act=torch.stack(xs)
        assert act.shape==(24,6,6144) and grad.shape==(24,4,2048)
        assert grad.isfinite().all() and act.isfinite().all()
        return act,grad,value.detach()
    finally:
        for h in taps:h.remove()
def pilot():
    pre=fit_check()
    c=dev('train',177)
    with GPUModels(controller=False) as m:
        m.activate('target')
        x,g,z=observations(m,c)
        print('24-layer measurement',peak(),x.shape,g.shape)
        v=F.normalize(x[0,0],dim=0).requires_grad_()
        u=F.normalize(g[0,0],dim=0).requires_grad_()
        b,mask,last=batch(m,[c['groups'][k][0][1] for k in ['rewrite','blind_paraphrases','blind_neighbors']])
        def hook(mod,args,y):return y+((args[0].detach().float()@v).unsqueeze(-1)*u).to(y)
        h=m.layers()[0].mlp.down_proj.register_forward_hook(hook)
        try:
            logits=m._model(input_ids=b,attention_mask=mask,use_cache=False,logits_to_keep=last.unique(sorted=True)).logits
            logits.float().log_softmax(-1)[:,:,1].sum().backward()
        finally:h.remove()
        assert all(t.grad.isfinite().all() and t.grad.norm()>0 for t in [u,v])
        with applied_edit(m,dict(layer=0,vector=u.detach(),key=v.detach()),1) as change:
            assert change['entries_changed']>0
        return dict(preflight=pre,gradient_peak_mib=peak(),first_layer_gradients=[float(t.grad.norm()) for t in [u,v]],rollback=True)
def omni():
    import dwsp_locality_train as native
    native.progress=lambda *a,**kw:None
    from dwsp_locality_train import load_model,features
    d=load_model()
    v=features(d,[('Correct the requested association in Qwen.','Will the new answer generalize?')]*4,'pilot')
    return dict(peak_mib=peak(),shape=list(v.shape))


def activate(m):
    model=m.activate('target')
    # Text-only forwards. Release the unused vision tower on this in-memory copy.
    if hasattr(model.model,'visual'):
        model.model.visual=None
        torch.cuda.empty_cache()
    return model
def tick(i,n):
    if i%10==0 or i==n: print('progress',i,'/',n,'peakMiB',peak(),flush=True)
def excluded():
    s=prior_subjects()
    for group in ['train','val','test','zs']:
        for f in (OLD/group).glob('*.json'):s.add(subject_key(read(f)['subject']))
    for f in Path('runs').glob('counterfact-*/zsre_transfer_results.json'):
        s.update(subject_key(c['subject']) for c in read(f)['cases'])
    return s
def mmlu_items():
    sys.path.insert(0,'.cache/boolq-reader')
    import duckdb
    from collections import defaultdict
    d=defaultdict(list)
    old=set(read(OLD/'mmlu.json')['ids'])
    for id,cat,q,opts,gold in duckdb.sql("SELECT question_id, category, question, options, answer_index FROM 'data/mmlu_pro_test.parquet' ORDER BY question_id").fetchall():
        if id in old: continue
        options='\n'.join(f'{chr(65+j)}. {o}' for j,o in enumerate(opts))
        d[cat].append(dict(id=id,subject=cat,gold=gold,n=len(opts),text=f'Question: {q}\n{options}\nAnswer:'))
    rng=random.Random(SEED)
    assert len(d)==14
    return [v for cat in sorted(d) for v in rng.sample(d[cat],20)]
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
    spec=dict(seed=SEED,hashes=hashes,cf=cfids,zs=zsids,zrefs=[i for i,r in zs[-6:]],mmlu=mm,
        train=[dev('train',i)['case_id'] for i in range(400)],validation=[dev('val',i)['case_id'] for i in range(80)],
        models=dict(A='B objective refit',B='D objective refit',C='gradient control, learned scalar',D='numerical generator',E='d1-conditioned generator',F='d1 and damage objective'),
        primary='100 highest ranked edits of 200 per policy. Strict flips and previously correct hidden nearby answers lost. E vs D isolates conditioning. F vs B tests full change.',
        secondary='Validation cutoffs, CounterFact+ score and KL, 50 of 100 zsRE, BoolQ dev 3270, 280 MMLU-Pro items on ten seeded matched edits per policy.',
        targets='Benefit AUC .80, risk AUC .85, strict 50, harmful <=25, hidden neighborhood >=.87. No test feedback, one generated update per case.',
        training='400 prior train, 80 validation, one seeded refit per trainable model. Gradient controls and learned editors use first-token evidence. Validation median for generated policy thresholds.',
        preflight=pre)
    save(P/'protocol.json',spec)
    return dict(sha=sha(P/'protocol.json'),peak=peak())
def protocol():
    assert sha(P/'protocol.json')==read(P/'register.done')['sha']
    return read(P/'protocol.json')
def trainAB():
    import phase15_train as tr
    protocol()
    tr.MODELS=M
    M.mkdir(exist_ok=True,parents=True)
    tr.progress=lambda stage,**v:print(stage,v,flush=True) if 'encoding' in stage else None
    tr.native.progress=tr.progress
    records=[dev(k,i) for k,n in [('train',400),('val',80)] for i in range(n)]
    y=tr.target(records)
    model=tr.load_model()
    sc=model.head.scorer
    initial={k:v.detach().cpu().clone() for k,v in sc.state_dict().items()}
    x=tr.encode(model,records,'training16','C')
    result={}
    for v,prior,seed in [('A','B',1543),('B','D',1531)]:
        trial=tr.fit(sc,initial,x[:,:,:len(tr.TASKS[prior])],y,prior,seed)
        save(P/f'fit_{v}.json',trial)
        result[v]=trial['best']
    return dict(peak=peak(),selected=result)


def testcases():
    s=protocol()
    data={r['case_id']:r for r in read(Path('data/counterfact.json')) if r['case_id'] in s['cf']}
    cases=[]
    banned=excluded()
    for i in s['cf']:
        r=data[i]; sub,g=prompt_groups(r); req=r['requested_rewrite']
        cases.append(dict(case_id=i,subject=sub,old=req['target_true']['str'],new=req['target_new']['str'],relation=req['relation_id'],groups=g))
    zs=read(Path('data/zsre_mend_eval.json'))
    refs=[zs[i]['src'].rstrip() for i in s['zrefs']]
    for i,old in s['zs']:
        r=zs[i]
        new=r['answers'][0].strip()
        q=('source',r['src'].rstrip(),' '+new,' '+old)
        cases.append(dict(case_id=i,subject=r['subject'],old=old,new=new,relation='zsRE',reference_prompts=refs,
             groups=dict(rewrite=[q],seen_paraphrase=[],seen_neighbors=[])))
    for c in cases:
        k=subject_key(c['subject'])
        assert k not in banned
        banned.add(k)
    return cases
def context():
    import dwsp_locality_train as native
    native.progress=lambda *a,**kw: None
    cases=[dev(k,i) for k,n in [('train',400),('val',80)] for i in range(n)]+testcases()
    requests=[]
    for c in cases:
        prompt=c['groups']['rewrite'][0][1]
        context=f"Knowledge edit for {c['subject']}. Relation {c['relation']}. Original: {prompt} {c['old']}. Requested: {prompt} {c['new']}."
        requests.append((context,"Should this fact change apply to a new wording without affecting related subjects?"))
    d=native.load_model()
    v=native.features(d,requests,'conditioning',batch_size=8)
    # Difference of native System One representations for yes vs no, before scorer.
    v=(v[:,1]-v[:,0]).float()
    assert v.isfinite().all() and v.std(0).mean()>0
    save_file({'d1':v.half().contiguous()},str(P/'context.safetensors'))
    return dict(peak=peak(),shape=list(v.shape),hash=sha(P/'context.safetensors'))
def contexts():
    f=P/'context.safetensors'
    assert sha(f)==read(P/'context.done')['hash']
    x=load_file(str(f),device='cuda')['d1'].float()
    return ((x-x[:400].mean(0))/x[:400].std(0).clamp_min(1e-5)).clamp(-4,4)
def proposeAB():
    from dwsp_cf_editor import EDITOR_SPECS,optimize_edit
    from dwsp_cf_experiment import STRENGTHS
    from dwsp_locality import projections
    from phase15_data import enrich
    from phase15_train import enriched
    fit_check()
    samples=testcases()
    folder=P/'controls'
    folder.mkdir(exist_ok=True)
    # Same proposal construction as P15. Extra references exclude every test subject.
    pool={}
    banned={subject_key(c['subject']) for c in samples}
    records=read(Path('data/counterfact.json'))
    random.Random(SEED).shuffle(records)
    for r in records:
        q=r['requested_rewrite']
        if subject_key(q['subject']) not in banned:
            pool.setdefault((q['relation_id'],q['target_true']['str']),[]).append(q['prompt'].format(q['subject']).rstrip())
    del records
    with GPUModels(controller=False) as m:
        activate(m)
        for i,c in enumerate(samples):
            f=folder/f'{i}.safetensors'
            meta=folder/f'{i}.json'
            if not meta.exists():
                g=c['groups']
                before={k:m.score(g[k],batch_size=4) for k in ['rewrite','seen_paraphrase']}
                if i>=200:before['seen_paraphrase']=before['rewrite']
                c['before']=before
                if i<200:
                    avoid={r[1] for grp in g.values() for r in grp}
                    extras=[p for p in dict.fromkeys(pool.get((c['relation'],c['old']),[])) if p not in avoid][:4]
                    c['reference_prompts']=[r[1] for r in g['seen_neighbors']]+extras
                edits=[];tensors={}
                for l,pos in EDITOR_SPECS:
                    e=optimize_edit(m,c['subject'],g['rewrite']+g['seen_paraphrase'],g['seen_neighbors'],l,pos)
                    edits.append(e)
                    for k in ['key','vector']:tensors[f'layer{l}_{pos}.{k}']=e[k].contiguous()
                est=projections(m,edits,c['reference_prompts'],c['old'],c['new'])
                c['candidates']=[]
                for j,((l,pos),e) in enumerate(zip(EDITOR_SPECS,edits)):
                    for strength in STRENGTHS:
                        forecast=[dict(margin=v['margin'],shift=v['slopes'][j]*strength,overlap=v['overlap'][j]*strength) for v in est]
                        c['candidates'].append(dict(action='edit',layer=l,position=pos,strength=strength,key_norm=e['key_norm'],
                            fitted_vector_norm=e['direction_norm'],forecast=forecast))
                enrich(m,c,tensors)
                save_file(tensors,str(f))
                save(meta,dict(id=c['case_id'],hash=sha(f),inputs=[enriched(c,o) for o in c['candidates']]))
            assert read(meta)['id']==c['case_id'] and read(meta)['hash']==sha(f)
            tick(i+1,300)
    return dict(peak=peak(),subjects=300)
def decideAB():
    import phase15_train as tr
    tr.native.progress=lambda *a,**kw:None
    d=tr.load_model()
    prompts=[(s,q) for i in range(300) for s in read(P/'controls'/f'{i}.json')['inputs'] for q in tr.QUESTIONS]
    parts=[]
    for off in range(0,len(prompts),600):
        parts.append(tr.features(d,prompts[off:off+600],'decisions',batch_size=12))
        tick(off+600,len(prompts))
    x=torch.cat(parts).reshape(300,6,5,2,-1)
    choices=[]
    for i in range(300): choices.append({})
    for v,n in [('A',2),('B',5)]:
        trn=read(P/f'fit_{v}.json')
        assert sha(trn['weights'])==trn['sha256']
        d.head.scorer.load_state_dict(load_file(trn['weights']))
        prob=tr.predict(d.head.scorer,x[:,:,:n])
        ranks=tr.value(prob)
        for i,r in enumerate(choices):
            j=int(ranks[i].argmax());l,pos=tr_specs()[j//2]
            strength=[.65,1.0][j%2]
            conf=float(ranks[i,j])
            r[v]=dict(layer=l,position=pos,strength=strength,score=conf,natural=conf>trn['best']['cutoff'],
               benefit=float(prob[i,j,0]),risk=float(prob[i,j,1]),all_probs=prob[i].tolist(),option=j)
    save(P/'AB.json',choices)
    return dict(peak=peak(),hash=sha(P/'AB.json'))
def tr_specs():
    from dwsp_cf_editor import EDITOR_SPECS
    from dwsp_cf_experiment import STRENGTHS
    assert STRENGTHS==(.65,1.)
    return EDITOR_SPECS


def unit(x):return F.normalize(x,dim=-1,eps=1e-7)
def evidence(m,c,norms):
    x,g,z=observations(m,c)
    xp=x[:,[0,1,4,5]]
    t=unit(xp); h=unit(g); a=unit(x[:,2:4])
    # Shared structure for any of the 24 matrices. Gradient alignment,
    # activity overlap and coherence across visible target prompts.
    xn=xp.norm(dim=-1)
    gn=g.norm(dim=-1)
    align=(h[:,::2]*h[:,1::2]).sum(-1)
    cross=(t[:,::2]*t[:,1::2]).sum(-1)
    overlap=(t@a.transpose(1,2)).abs().amax(-1)
    sensitivity=(xn*gn).clamp_min(1e-6).log()
    sal=(sensitivity.reshape(24,2,2).mean(-1).clamp(-4,5)*.36
         +.8*align+1.3*cross-2*overlap.reshape(24,2,2).mean(-1))
    loc=torch.arange(24,device='cuda')/23.
    feat=torch.cat([(xn.log()-2.5),gn.clamp_min(1e-6).log().clamp(-6,4)*.4,align,cross,overlap,
        z[None].expand(24,2).clamp(-20,20)/5,loc[:,None],(norms[:,None]/30-1),sal],1)
    assert feat.shape==(24,22) and feat.isfinite().all()
    return feat,t,h,a,sal,norms
class Generator(nn.Module):
    """Shared d1-conditioned numerical head. D suppresses d1. C learns only step size."""
    def __init__(self,v):
        super().__init__()
        self.v=v
        if v=='C':
            self.step=nn.Parameter(torch.tensor(-.45))
            return
        self.condition=nn.Linear(1024,12,bias=False)
        if v=="D":self.condition.requires_grad_(False)
        self.net=nn.Sequential(nn.Linear(34,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,15))
    def forward(self,ev,ctx,training=False):
        feat,t,h,guard,sal,norms=ev
        if self.v=='C':
            knobs=torch.zeros((24,15),device='cuda')
            knobs[:,0]=self.step
        else:
            cond=self.condition(ctx).tanh() if self.v in 'EF' else feat.new_zeros(12)
            knobs=self.net(torch.cat((feat,cond.expand(24,-1)),dim=1))
        # The 24 layer logits and two continuous mixtures have no hard shortlist.
        scores=sal.logsumexp(1)+knobs[:,1]
        policy=torch.distributions.Categorical(logits=scores)
        layer=int(policy.sample() if training and self.v!='C' else scores.argmax())
        s=knobs[layer]
        mixture=sal[layer].repeat_interleave(2)
        du=(mixture+s[2:6]).softmax(0)@h[layer]
        dv=(mixture+s[6:10]).softmax(0)@t[layer]
        # Learn elementwise nonlinear transformations and strength of guard removal.
        u=unit(du*(1+.85*torch.tanh(s[10]*du.abs()*45)))
        v=unit(dv*(1+.85*torch.tanh(s[11]*dv.abs()*78)))
        a=guard[layer]
        correction=a.T@torch.linalg.solve(a@a.T+.05*torch.eye(2,device='cuda'),a@v)
        v=unit(v-(2*s[12].sigmoid())*correction)
        alpha=norms[layer]*.075*torch.sigmoid(s[0] if self.v=='C' else s[0]-.45)
        if self.v=='C':
            score=scores[layer]
        elif self.v=='F':
            score=s[13].sigmoid()*(1-s[14].sigmoid())
        else:score=s[13].sigmoid()
        return dict(layer=layer,key=v,vector=u,strength=alpha,score=score,params=knobs,
                    logits=scores,logp=scores.log_softmax(0)[layer],entropy=policy.entropy())
def networks():
    out={}
    for v in 'CDEF':
        torch.manual_seed(SEED)
        out[v]=Generator(v).cuda()
    return out
def layer_norms(m):
    return torch.stack([m.matrix(j).norm(dtype=torch.float32) for j in range(24)])
def training_batch(m,c,i):
    g=c['groups']
    prompts=g['rewrite']+g['blind_paraphrases']+[g['blind_neighbors'][j%8] for j in [i,i+4]]
    x,mask,last=batch(m,[r[1] for r in prompts])
    pairs=torch.tensor([[m._tokenizer.encode(t,add_special_tokens=False)[0] for t in r[2:4]] for r in prompts],device='cuda')
    def run():
        pos=last.unique(sorted=True)
        scores=m._model(input_ids=x,attention_mask=mask,logits_to_keep=pos,use_cache=False).logits
        scores=scores[torch.arange(4,device='cuda'),torch.searchsorted(pos,last)].float()
        z=scores.gather(1,pairs)
        return z[:,0]-z[:,1],scores[2:].log_softmax(-1)
    with torch.no_grad():base,prior=run()
    return run,base,prior
def learn(m,c,ev,ctx,gen,optim,targets,draw):
    v=gen.v
    edit=gen(ev,ctx,training=True)
    j=edit['layer'];alpha=edit['strength']
    run,before,prior=targets
    def straight_through(mod,args,y):
        # Forward uses real rounded BF16 weights. Backward uses the continuous rank-one derivative.
        shift=(args[0].detach().float()@edit['key'])[...,None]*(alpha*edit['vector'])
        return y+(shift-shift.detach()).to(y)
    optim.zero_grad(set_to_none=True)
    with applied_edit(m,edit,alpha):
        hook=m.layers()[j].mlp.down_proj.register_forward_hook(straight_through)
        try:
            after,logp=run()
            kl=(prior.exp()*(prior-logp)).sum(-1).mean().clamp_min(0)
            lost=((before[2:]>0)&(after[2:]<=0)).float()
            both=(after[:2]>0).all().float()
            loss=F.softplus(1-after[:2]).mean()+(.55 if v!='F' else 1.25)*kl+.075*alpha.square()
            if v!='C':
                # Layer-wise warm supervision from P15's train split only.
                rows=[o for o in c['candidates'] if o['action']=='edit']
                aux=torch.tensor([[float(o['metrics']['rewrite'] and o['metrics']['blind_paraphrase']),
                                   float(o['metrics']['blind_neighbors_lost']>0)] for o in rows],device='cuda')
                layers=[o['layer'] for o in rows]
                aux_logits=edit['params'][layers,13:15]
                n=2 if v=='F' else 1
                loss=loss+.4*F.binary_cross_entropy_with_logits(aux_logits[:,:n],aux[:,:n])
                labs=torch.stack([both,lost.max()])
                loss=loss+F.binary_cross_entropy_with_logits(edit['params'][j,13:13+n],labs[:n])
                reward=both-(1.5 if v=='F' else .6)*lost.max()-.15*kl.detach().clamp(max=2)
                loss=loss-.24*edit['logp']*(reward-draw)-.015*edit['entropy']
            else:reward=both-lost.max()
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward()
            nn.utils.clip_grad_norm_(gen.parameters(),1.,error_if_nonfinite=True)
            optim.step()
        finally:hook.remove()
    return [float(loss.detach()),float(both),float(lost.max()),float(kl.detach()),float(alpha.detach()),float(reward)]
def fitgen():
    fit_check();ctx=contexts()
    nets=networks()
    opt={v:torch.optim.AdamW(net.parameters(),lr=.02 if v=='C' else .002,weight_decay=.001) for v,net in nets.items()}
    running={v:0. for v in nets}
    history={v:[] for v in nets}
    order=list(range(400));random.Random(SEED).shuffle(order)
    with GPUModels(controller=False) as m:
        activate(m)
        norms=layer_norms(m)
        for step,i in enumerate(order):
            c=dev('train',i)
            ev=evidence(m,c,norms)
            targets=training_batch(m,c,i)
            for v in nets:
                torch.cuda.manual_seed(SEED+step)
                row=learn(m,c,ev,ctx[i],nets[v],opt[v],targets,running[v])
                running[v]=.95*running[v]+.05*row[-1]
                history[v].append(row)
            del targets,ev
            tick(step+1,400)
            if step==0:print('first training loss',{v:x[0][0] for v,x in history.items()},'peak',peak())
    result={}
    for v,net in nets.items():
        name=M/f'editor_{v}.safetensors'
        save_file(net.state_dict(),str(name))
        result[v]=dict(path=str(name),hash=sha(name),parameters=sum(p.numel() for p in net.parameters() if p.requires_grad))
    save(P/'learning.json',dict(order=order,history=history,fields=['loss','both','harm','kl','strength','reward']))
    return dict(peak=peak(),models=result)


@torch.no_grad()
def generate():
    fit_check()
    nets=networks()
    ctx=contexts()
    for name,net in nets.items():
        rec=read(P/'fitgen.done')['models'][name]
        assert sha(rec['path'])==rec['hash']
        net.load_state_dict(load_file(rec['path']))
        net.eval()
    samples=testcases()
    out=P/'generated';out.mkdir(exist_ok=True)
    val={k:[] for k in nets}
    trace=[]
    with GPUModels(controller=False) as m:
        activate(m)
        norms=layer_norms(m)
        for i in range(380):
            c=dev('val',i) if i<80 else samples[i-80]
            path=out/f'{i-80}.json'
            f=out/f'{i-80}.safetensors'
            if i<80 or not path.exists():
                with torch.enable_grad():ev=evidence(m,c,norms)
                info={};tensors={}
                for v,net in nets.items():
                    edit=net(ev,ctx[i+400])
                    if i<80:
                        val[v].append(float(edit['score']));continue
                    j=edit['layer']
                    strength=float(edit['strength'])
                    assert math.isfinite(strength) and strength>0
                    for k in ['vector','key']:
                        assert edit[k].isfinite().all() and edit[k].norm()>.99
                        tensors[v+'.'+k]=edit[k].contiguous()
                    params=edit['params'][j]
                    row=dict(layer=j,strength=strength,score=float(edit['score']),layer_logits=edit['logits'].tolist(),
                          benefit=None if v=='C' else float(params[13].sigmoid()),risk=float(params[14].sigmoid()) if v=='F' else None)
                    if v in 'EF':
                        empty=net(ev,torch.zeros_like(ctx[0]))
                        row['zero_context']=dict(layer=empty['layer'],strength=float(empty['strength']),score=float(empty['score']))
                    info[v]=row
                if i>=80:
                    save_file(tensors,str(f))
                    save(path,dict(id=c['case_id'],hash=sha(f),decisions=info))
            if i>=80:
                z=read(path)
                assert z['id']==c['case_id'] and z['hash']==sha(f)
                trace.append(z['decisions'])
            tick(i+1,380)
    cut={v:float(torch.tensor(a).median()) for v,a in val.items()}
    for d in trace:
        for v in nets:d[v]['natural']=d[v]['score']>cut[v]
    save(P/'CDEF.json',trace)
    return dict(peak=peak(),threshold=cut,hash=sha(P/'CDEF.json'))
def lock():
    samples=testcases()
    ab=read(P/'AB.json');gen=read(P/'CDEF.json')
    assert sha(P/'AB.json')==read(P/'decideAB.done')['hash'] and sha(P/'CDEF.json')==read(P/'generate.done')['hash']
    out=[]
    for i,(c,a,g) in enumerate(zip(samples,ab,gen,strict=True)):
        hashes={}
        for key in ('controls','generated'):
            meta=read(P/key/f'{i}.json')
            assert meta['id']==c['case_id'] and meta['hash']==sha(P/key/f'{i}.safetensors')
            hashes[key]=meta['hash']
        out.append(dict(id=c['case_id'],subject=c['subject'],new=c['new'],old=c['old'],task='CF' if i<200 else 'zsRE',
            hashes=hashes,**a,**g))
    for v in NAMES:
        for grp in [out[:200],out[200:]]:
            for rank,d in enumerate(sorted(grp,key=lambda r:-r[v]['score']),1):
                d[v].update(rank=rank,matched=rank<=len(grp)//2)
        picks=[i for i,d in enumerate(out[:200]) if d[v]['matched']]
        for i in random.Random(SEED).sample(picks,10):out[i][v]['mmlu']=True
    assert not (P/'results').exists()
    save(P/'decisions.json',out)
    return dict(hash=sha(P/'decisions.json'),count=len(out),test_started=False)
def locked():
    assert sha(P/'decisions.json')==read(P/'lock.done')['hash']
    return read(P/'decisions.json')
def recover(i,d,v):
    r=d[v]
    src='controls' if v in 'AB' else 'generated'
    f=P/src/f'{i}.safetensors'
    assert sha(f)==d['hashes'][src]
    tensors=load_file(str(f),device='cuda')
    prefix=f"layer{r['layer']}_{r['position']}" if v in 'AB' else v
    return dict(layer=r['layer'],key=tensors[prefix+'.key'],vector=tensors[prefix+'.vector'])
def eval_prompts(m,rows,per=6):
    # Mean log probabilities of complete answers. Score common prefixes once for one-token answers.
    tok=m._tokenizer
    chunks=[]
    for start in range(0,len(rows),per):
        group=rows[start:start+per]
        seqs=[]; idx=[]; targets=[]
        for _,pre,*answers in group:
            ids=tok.encode(pre,add_special_tokens=False)
            for ans in answers:
                pair=tok.encode(pre+ans,add_special_tokens=False)
                assert pair[:len(ids)]==ids and len(pair)>len(ids)
                seq=pair[:-1]
                if seq not in seqs:seqs.append(seq)
                idx.append((seqs.index(seq),len(ids)-1,len(pair)-1))
                targets.append(pair[len(ids):])
        width=max(map(len,seqs))
        ids=torch.tensor([s+[tok.pad_token_id]*(width-len(s)) for s in seqs],device='cuda')
        mask=(torch.arange(width,device='cuda')[None,:]<torch.tensor(list(map(len,seqs)),device='cuda')[:,None]).long()
        pos=sorted({t for j,left,right in idx for t in range(left,right)})
        px=torch.tensor(pos,device='cuda')
        # Bound the size of the last projection for long completion sequences.
        if len(pos)*len(seqs)>110 and len(group)>1:
            chunks.extend(eval_prompts(m,group,1))
            continue
        with torch.no_grad():
            logits=m._model(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=px).logits
            results=[]
            for (j,left,right),target in zip(idx,targets):
                vals=logits[j,pos.index(left):pos.index(left)+len(target)].float()
                tokens=torch.tensor(target,device='cuda')
                probs=vals.log_softmax(-1)
                results.append((float(probs.gather(1,tokens[:,None]).mean()),(vals.argmax(-1)==tokens).tolist(),probs[0].clone()))
            del logits
            k=0
            for entry in group:
                if len(entry)==4:
                    chunks.append((results[k][0]-results[k+1][0],results[k][2] if entry[0].startswith('plus') else None))
                    k+=2
                else:
                    chunks.append(results[k][1]);k+=1
    return chunks
def test():
    from dwsp_cf_experiment import nkl
    fit_check()
    ds=locked()
    folder=P/'results';folder.mkdir(exist_ok=True)
    zs=read(Path('data/zsre_mend_eval.json'))
    with GPUModels(controller=False) as m:
        activate(m)
        for i,(d,c) in enumerate(zip(ds,testcases(),strict=True)):
            dest=folder/f'{i}.json'
            assert d['id']==c['case_id']
            if dest.exists():
                assert read(dest)['id']==d['id']
                continue
            if i<200:
                g=c['groups']
                prompts=g['rewrite']+g['blind_paraphrases']+g['blind_neighbors']+g['counterfact_plus']
                assert len(prompts)==18
                def measure():
                    rows=eval_prompts(m,prompts,5)
                    return [r[0] for r in rows],[r[1] for r in rows[10:]]
            else:
                r=zs[d['id']]
                prompts=[('src',r['src'].rstrip(),' '+c['new']),('rephrase',r['rephrase'].rstrip(),' '+c['new']),
                         ('loc',r['loc'].rstrip()+'?',' '+r['loc_ans'].strip())]
                def measure():return eval_prompts(m,prompts,3),[]
            base,ref=measure()
            case=dict(id=d['id'],before=base)
            for v in NAMES:
                if v=='B' and d[v]['option']==d['A']['option']:
                    case[v]=case['A'];continue
                e=recover(i,d,v)
                with applied_edit(m,e,d[v]['strength']) as delta:
                    assert delta['entries_changed']>0
                    val,dist=measure()
                    case[v]=dict(after=val,change=delta,kl=nkl(ref,dist))
                    del dist
            save(dest,case)
            tick(i+1,300)
    return dict(peak=peak(),records=300)
def boolq():
    import dwsp_locality_train as n
    n.progress=lambda *a,**kw:None
    sys.path.insert(0,'.cache/boolq-reader')
    import duckdb
    assert sha(n.BOOLQ)==protocol()['hashes']['boolq_validation.parquet']
    rows=duckdb.sql("SELECT passage, question, answer FROM 'data/boolq_validation.parquet'").fetchall()
    order=sorted(range(len(rows)),key=lambda i:len(rows[i][0]))
    assert len(order)==3270
    req=[(rows[i][0],rows[i][1].rstrip('?')+'?') for i in order]
    model=n.load_model()
    y=torch.tensor([rows[i][2] for i in order])
    pieces=[]
    for i in range(0,3270,300):
        pieces.append(n.features(model,req[i:i+300],'boolq',batch_size=6))
        tick(i+len(pieces[-1]),3270)
    x=torch.cat(pieces)
    out=dict(order=order,gold=y.tolist())
    for v in ['base','A','B']:
        if v!='base':
            t=read(P/f'fit_{v}.json')
            assert sha(t['weights'])==t['sha256']
            model.head.scorer.load_state_dict(load_file(t['weights']))
        with torch.no_grad():
            p=torch.cat([n.raw_logits(model.head.scorer,a.cuda()).sigmoid().cpu() for a in x.split(64)])
        out[v]=dict(correct=int(((p>=.5)==y).sum()),yes=p.tolist())
    save(P/'boolq.json',out)
    return dict(peak=peak(),right={v:out[v]['correct'] for v in ['base','A','B']})
def mmlu():
    from dwsp_locality_mmlu import prepare,score
    fit_check()
    ds=locked()
    items=mmlu_items()
    assert [r['id'] for r in items]==protocol()['mmlu']
    folder=P/'mmlu';folder.mkdir(exist_ok=True)
    with GPUModels(controller=False) as m:
        model=activate(m)
        batches,letters=prepare(m._tokenizer,items)
        before=score(model,batches,letters)
        base=dict(ids=[r['id'] for r in items],gold=[r['gold'] for r in items],baseline=before)
        f=folder/'base.json'
        if f.exists():assert read(f)==base
        else:save(f,base)
        k=0
        for i,d in enumerate(ds[:200]):
            for v in NAMES:
                if not d[v].get('mmlu'):continue
                dest=folder/f'{v}_{i}.json'
                if not dest.exists():
                    with applied_edit(m,recover(i,d,v),d[v]['strength']):
                        pred=score(model,batches,letters)
                    save(dest,dict(id=d['id'],pred=pred))
                assert read(dest)['id']==d['id']
                k+=1;tick(k,60)
        assert k==60 and score(model,batches,letters)==before
    return dict(peak=peak(),count=k,restored=True)


def verify():
    """Small repeatability audit on one seeded selected edit per policy and dataset."""
    from dwsp_benchmark_retest import token_accuracy
    from dwsp_cf_experiment import nkl
    fit_check()
    ds=locked()
    cases=testcases()
    zs=read(Path('data/zsre_mend_eval.json'))
    checks=[]
    with GPUModels(controller=False) as m:
        activate(m)
        for v in NAMES:
            for start,end in [(0,200),(200,300)]:
                i=random.Random(SEED+16).choice([j for j in range(start,end) if ds[j][v]['matched']])
                d=ds[i];c=cases[i];saved=read(P/'results'/f'{i}.json')
                if start==0:
                    g=c['groups']
                    rows=g['rewrite']+g['blind_paraphrases']+g['blind_neighbors']+g['counterfact_plus']
                    def score():
                        q=eval_prompts(m,rows,5)
                        return [p[0] for p in q],[p[1] for p in q[10:]]
                else:
                    r=zs[c['case_id']]
                    rows=[('src',r['src'].rstrip(),' '+c['new']),('rephrase',r['rephrase'].rstrip(),' '+c['new']),
                          ('loc',r['loc'].rstrip()+'?',' '+r['loc_ans'].strip())]
                    def score():return eval_prompts(m,rows,3),[]
                base,prior=score()
                with applied_edit(m,recover(i,d,v),d[v]['strength']) as delta:
                    val,dist=score()
                assert delta['entries_changed']==saved[v]['change']['entries_changed']
                if start==0:
                    shift=max(abs(x-y) for a,b in [(base,saved['before']),(val,saved[v]['after']),(nkl(prior,dist),saved[v]['kl'])] for x,y in zip(a,b,strict=True))
                    assert shift<1e-5
                else:
                    assert base==saved['before'] and val==saved[v]['after']
                    shift=0
                checks.append(dict(index=i,version=v,drift=shift))
    return dict(checks=checks,peak=peak())
if __name__=='__main__':
    torch.manual_seed(SEED);random.seed(SEED)
    stage=sys.argv[1]
    print('STAGE',stage,flush=True)
    info=globals()[stage]()
    print('DONE',stage,info,flush=True)
    save(P/(stage+'.done'),info or {})
