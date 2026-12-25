"""Phases 17-19, controlled study of d1-directed Qwen edits. Run via milestone1_guard.py only."""
from phase16 import *
import phase16 as prev
from contextlib import ExitStack,contextmanager
from statistics import mean
from collections import Counter
import numpy as np
import gzip
HIST=Path("runs/phase16")
P=Path("runs/milestone1")
M=MODEL_DIR/"DWSP-d1-omni-600M-scorer"/"milestone1"
SEED=170819
V="ABCDEFGSHI" # S shuffled, H two and I three layers
prev.P=P
prev.SEED=SEED
exclude_old=prev.excluded
def excluded():
    return exclude_old() | {subject_key(q["subject"]) for q in read(HIST/"decisions.json")}
prev.excluded=excluded
def mmlu_items():
    sys.path.insert(0,'.cache/boolq-reader')
    import duckdb
    from collections import defaultdict
    d=defaultdict(list)
    old=set(read(OLD/'mmlu.json')['ids']) | set(read(HIST/'protocol.json')['mmlu'])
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
        models=dict(A='phase16 B selector',B='phase16 F generator',C='native d1 layer',D='native + feature gates',E='native + continuous strength and direction',F='offline policy update from E',G='randomized d1 head without pretrained context',S='F layer evidence shuffled',H='F two layers',I='F three layers'),
        primary='Phase 17 strict successes, harmful edits and previously correct nearby answers lost on top 100/200 per system. F vs G and S. Locked before outcomes. Report free validation threshold too.',
        transfer='100 zsRE, 50 selected per policy. 280 previously unused MMLU-Pro questions after seeded individual edits. BoolQ validation 3270. CounterFact+ on eight hidden neighbors.',
        multilayer='Phase 18 same subjects, top two or three F layers with combined update norm equal to single F. Compare H and I with F.',
        sequence='Phase 19 replay precomputed F and H patches without reset within ten sequences of ten selected subjects. Same groups and order. Re-test all prompts at the end, compare against isolated edits and repeat after fresh reload.',
        training='400 historical training subjects, 80 validation. Four distinct randomized layers per training subject, full target comparisons. 24 layer diagnosis. d1 native head with learned input projection, supervised initialization and offline contextual bandit. No test-time outcome selection.',
        preflight=pre)
    save(P/'protocol.json',spec)
    for v in 'AB':
        save(P/f'fit_{v}.json',read(HIST/f'fit_{v}.json'))
    return dict(sha=sha(P/'protocol.json'),peak=peak())
prev.mmlu_items=mmlu_items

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
    for v,n in [('B',5)]:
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


def put(file,data):
    tmp=file.with_suffix('.partial')
    tmp.write_bytes(gzip.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),compresslevel=3,mtime=0))
    tmp.replace(file)
def get(file):return json.loads(gzip.decompress(file.read_bytes()))
def loggrad(m,c,row):
    """Derivative of mean log p of ALL requested tokens at unmodified weights."""
    _,pre,ans,foil=row
    e=encode_prompt(m._tokenizer,pre,c['subject'],ans)
    start=e['prefix_length']
    tokens=e['input']; pos=[start-1,e['subject']]
    x=[];y=[]
    def capture(layer,inputs,out):
        x.append(inputs[0].detach()[0,pos].float())
        if not out.requires_grad:out.requires_grad_(True)
        y.append(out)
        return out
    hooks=[l.mlp.down_proj.register_forward_hook(capture) for l in m.layers()]
    try:
        logits=m._model(input_ids=tokens[:,:-1],use_cache=False,logits_to_keep=tokens.shape[1]-start).logits[0].float()
        obj=logits.log_softmax(-1).gather(1,tokens[0,start:,None]).mean()
        grads=torch.autograd.grad(obj,y)
        return torch.stack(x),torch.stack([a[0,pos].float() for a in grads])
    finally:
        for h in hooks:h.remove()
@torch.no_grad()
def references(m,c):
    seen=c['groups'].get('seen_neighbors')
    prompts=[r[1] for r in seen] if seen else c['reference_prompts'][:2]
    ids,mask,last=batch(m,prompts)
    x=[]
    def tap(mod,args):
        x.append(args[0][torch.arange(2,device='cuda'),last].float())
    taps=[b.mlp.down_proj.register_forward_pre_hook(tap) for b in m.layers()]
    try:m._model(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=1)
    finally:
        for t in taps:t.remove()
    return torch.stack(x)
def signals(m,c,norms):
    g=c['groups']
    targets=g['rewrite']+g['seen_paraphrase']
    a,b=loggrad(m,c,targets[0])
    x,y=loggrad(m,c,targets[1]) if len(targets)>1 else (a,b)
    z=references(m,c)
    X=torch.stack([a[:,0],x[:,0],a[:,1],x[:,1]],dim=1)
    Y=torch.stack([b[:,0],y[:,0],b[:,1],y[:,1]],dim=1)
    t,h,guard=unit(X),unit(Y),unit(z)
    margins=[v[0] for v in eval_prompts(m,targets)]
    if len(margins)==1:margins*=2
    # One vector per actual layer. No hand-coded layer prior or top-k filter.
    content=t.mean(1)
    features=torch.cat([X.norm(dim=-1).clamp_min(1e-6).log(),Y.norm(dim=-1).clamp_min(1e-6).log(),
        (t[:,::2]*t[:,1::2]).sum(-1),(h[:,::2]*h[:,1::2]).sum(-1),
        (t@guard.transpose(1,2)).abs().amax(-1),norms[:,None],torch.arange(24,device='cuda')[:,None],
        torch.tensor(margins,device='cuda').expand(24,2),
        content.view(24,8,-1).norm(dim=-1),guard.mean(1).view(24,8,-1).norm(dim=-1)],1)
    assert features.shape==(24,36) and features.isfinite().all()
    return features,t,h,guard,norms
def executor(signals,j,p):
    """Parameter-free decoder. 8 MLP input gates, position blend, gradient shape, strength, source blend."""
    feat,t,h,refs,norms=signals
    p=torch.as_tensor(p,device='cuda',dtype=torch.float32)
    pos=.05+.9*torch.sigmoid(1.5*p[8])
    mix=.15+.7*torch.sigmoid(p[11])
    comb=torch.stack([(1-pos)*mix,(1-pos)*(1-mix),pos*mix,pos*(1-mix)])
    dv=comb@t[j]
    du=comb@h[j]
    # Suppress the two least preferred channel blocks out of eight.
    gate=(.35+1.3*p[:8].sigmoid()) if p[:8].abs().sum()>0 else torch.ones(8,device='cuda')
    if p[:8].abs().sum()>0:gate[torch.topk(gate,2,largest=False).indices]=0
    mask=gate.repeat_interleave(768)
    direction=unit(du.sign()*du.abs().clamp_min(1e-12).pow(.12+.76*p[9].sigmoid()))
    a=refs[j]*mask
    v=dv*mask
    key=unit(v-a.T@torch.linalg.solve(a@a.T+.025*torch.eye(2,device='cuda'),a@v))
    strength=float(norms[j]*(.009+.045*torch.sigmoid(1.3*p[10])))
    if float(direction.norm())<.99:
        direction=unit(h[j,0])
    assert .99<float(key.norm())<1.01 and .99<float(direction.norm())<1.01
    return {'layer':int(j),'key':key,'vector':direction},strength
def cfrows(c,plus=True):
    g=c['groups']
    return g['rewrite']+g['blind_paraphrases']+g['blind_neighbors']+(g['counterfact_plus'] if plus else [])
def cfscore(m,c,plus=True):
    rows=eval_prompts(m,cfrows(c,plus),5)
    return [q[0] for q in rows],[q[1] for q in rows[10:]]
def outcome(a,b):
    lost=sum(x>0 and y<=0 for x,y in zip(a[2:10],b[2:10],strict=True))
    both=b[0]>0 and b[1]>0
    strict=both and a[1]<=0 and lost==0
    return dict(both=int(both),strict=int(strict),lost=lost,harm=int(lost>0))
def gain(row):
    return 1.4*row['strict']+.55*row['both']-.95*row['harm']-.17*row['lost']+.1*math.tanh(min(row['margins'][:2])/3)-.04*row['norm']
def collect():
    fit_check()
    samples=testcases()
    (P/'signals').mkdir(exist_ok=True)
    ctx=contexts()
    hist=read(HIST/'fitgen.done')['models']['F']
    assert sha(hist['path'])==hist['hash']
    old=Generator('F').cuda().eval();old.load_state_dict(load_file(hist['path']))
    rng=random.Random(SEED)
    panels=[]
    while len(panels)<480:
        order=rng.sample(range(24),24)
        panels.extend([order[k:k+4] for k in range(0,24,4)])
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for i in range(780):
            c=dev('train',i) if i<400 else dev('val',i-400) if i<480 else samples[i-480]
            f=P/'signals'/f'{i}.gz'
            if not f.exists():
                ev=signals(m,c,norms)
                row=dict(id=c['case_id'],feat=ev[0].cpu().tolist())
                if i<480:
                    base,_=cfscore(m,c,False)
                    row.update(before=base,trials=[])
                    # All-layer diagnostic on 12 validation subjects. Only first 4 enter selection.
                    group=panels[i]
                    if 400<=i<412:group=group+[j for j in range(24) if j not in group]
                    for k,j in enumerate(group):
                        pr=np.random.default_rng(SEED+100*i+k).normal(size=12).clip(-2,2).tolist() if k<4 else [0.]*12
                        edit,strength=executor(ev,j,pr)
                        with applied_edit(m,edit,strength) as delta:b,_=cfscore(m,c,False)
                        trial=dict(layer=j,params=pr,strength=strength,norm=delta['relative_l2'],margins=b,**outcome(base,b))
                        trial['reward']=gain(trial)
                        row['trials'].append(trial)
                if i>=400:
                    prior=evidence(m,c,norms)
                    with torch.no_grad():
                        z=old(prior,ctx[i])
                        row['old']=dict(layer=z['layer'],strength=float(z['strength']),score=float(z['score']))
                        if i<480:
                            diag={}
                            for k,cols in [('position',[18]),('norm',[19]),('sensitivity',list(range(8))),('alignment',list(range(8,16))),('all',list(range(22)))]:
                                inp=prior[0].clone()
                                inp[:,cols]=inp[:,cols].mean(0)
                                diag[k]=old((inp,*prior[1:]),ctx[i])['layer']
                            diag['remove_d1']=old(prior,0*ctx[i])['layer']
                            row['diagnostic']=diag
                    del prior
                put(f,row)
            assert get(f)['id']==c['case_id']
            if (i+1)%20==0:tick(i+1,780)
    return dict(peak=peak(),cases=780,train_trials=1600,val_trials=560)


class LowRank(nn.Module):
    """Residual rank-eight adaptation inside the final native d1 decision transformer."""
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.down=nn.Linear(base.in_features,8,bias=False,device='cuda')
        self.up=nn.Linear(8,base.out_features,bias=False,device='cuda')
        nn.init.zeros_(self.up.weight)
    def forward(self,x):return self.base(x)+self.up(self.down(x))
class Router(nn.Module):
    def __init__(self,head,random_head=False):
        super().__init__()
        torch.backends.mha.set_fastpath_enabled(False)
        self.random_head=random_head
        self.head=head.requires_grad_(False).eval()
        self.head.head.layers[-1].linear2=LowRank(self.head.head.layers[-1].linear2)
        self.head.scorer[-1].requires_grad_(True)
        self.head.scorer[0].requires_grad_(True)
        self.project=nn.Linear(36,1024,device='cuda')
        self.control=nn.Linear(1024,12,device='cuda')
        nn.init.normal_(self.control.weight,std=.001)
        nn.init.zeros_(self.control.bias)
        self.eval()
    def forward(self,x,ctx):
        # Only the native transformer and its own scorer can rank layer markers.
        if self.random_head:ctx=ctx*0
        h=torch.cat((ctx[:,None],self.project(x)),dim=1)
        n=h.size(0)
        pad=torch.ones((n,25),device=h.device,dtype=torch.bool)
        pos=torch.arange(1,25,device=h.device).expand(n,-1)
        q=torch.zeros(n,device=h.device,dtype=torch.long)
        hidden=[]
        token=self.head.scorer.register_forward_pre_hook(lambda m,a:hidden.append(a[0]))
        try:logits=self.head(h,pad,pos,pad[:,1:],q)
        finally:token.remove()
        # Controls are read linearly from the same 24 d1 layer representations.
        return logits,1.8*torch.tanh(self.control(F.layer_norm(hidden[0],(1024,))))
    def snapshot(self):
        return {k:p.detach().cpu().clone() for k,p in self.named_parameters() if p.requires_grad}
    def restore(self,snapshot):
        assert set(snapshot)==set(k for k,p in self.named_parameters() if p.requires_grad)
        self.load_state_dict(snapshot,strict=False)
def router(d,random_head=False):
    from copy import deepcopy
    torch.manual_seed(SEED)
    head=deepcopy(d.head)
    if random_head:
        head=type(head)(1024,len(head.head.layers)).cuda()
    torch.manual_seed(SEED)
    return Router(head,random_head)
def dataset():
    rows=[get(P/'signals'/f'{i}.gz') for i in range(780)]
    x=torch.tensor([r['feat'] for r in rows],device='cuda')
    x=((x-x[:400].mean((0,1)))/x[:400].std((0,1)).clamp_min(1e-4)).clamp(-5,5)
    t=[r['trials'][:4] for r in rows[:480]]
    def col(k,dtype=torch.float32):
        return torch.tensor([[a[k] for a in r] for r in t],dtype=dtype,device='cuda')
    return x,contexts(),col('layer',torch.long),col('params'),col('reward'),rows
def optimize(model,ds,tag):
    x,ctx,layer,params,reward,rows=ds
    history=[];checkpoints={}
    ids=torch.arange(400,480,device='cuda')
    for phase,epochs,lr in [('supervised',16,.0012),('bandit',6,.00025)]:
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=.005)
        best=-1e9
        for epoch in range(epochs):
            losses=[]
            for b in torch.randperm(400,device='cuda').split(16):
                logits,p=model(x[b],ctx[b])
                l=layer[b]
                z=logits.gather(1,l)
                mu=p.gather(1,l[:,:,None].expand(-1,-1,12))
                r=reward[b]
                q=F.softmax(r*1.65,dim=1)
                imitation=-(q*z.log_softmax(1)).sum(1).mean()
                regression=(mu-params[b]).square().mean(-1)
                action=(regression*q).sum(1).mean()
                calibrated=F.smooth_l1_loss(z,r)
                entropy=-(logits.softmax(1)*logits.log_softmax(1)).sum(1).mean()
                loss=imitation+.55*calibrated+.32*action-.035*entropy
                if phase=='bandit':
                    # Logged randomized feedback. Advantage-weighted log probabilities,
                    # including the continuous controls under a unit-variance Gaussian.
                    adv=(r-r.mean(1,keepdim=True)).clamp(-2,2)
                    lp=logits.log_softmax(1).gather(1,l)-.5*regression*12
                    loss=.35*loss-(adv*lp).mean()+.025*mu.square().mean()
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(float(loss.detach()))
            with torch.no_grad():
                y,p=model(x[ids],ctx[ids])
                pred=y.gather(1,layer[ids])
                good=reward[ids].gather(1,pred.argmax(1,keepdim=True)).mean().item()
                mse=float((pred-reward[ids]).square().mean())
                score=good-.15*mse
                history.append(dict(phase=phase,epoch=epoch+1,mean_loss=mean(losses),panel_reward=good,mse=mse,score=score))
                if score>best:
                    best=score;state=model.snapshot();winner=history[-1]
        model.restore(state)
        name='G' if tag=='G' else ('E' if phase=='supervised' else 'F')
        if tag!='G' or phase=='bandit':
            dest=M/f'{name}.safetensors'
            save_file(state,str(dest))
            checkpoints[name]=dict(path=str(dest),hash=sha(dest),best=winner,nparams=sum(p.numel() for p in state.values()))
        print(tag,phase,'best',winner)
    return history,checkpoints
@torch.no_grad()
def actions(model,x,ctx,shuffle=False):
    out=[]
    for start in range(400,len(x),32):
        inp=x[start:start+32]
        if shuffle:inp=inp.roll(11,dims=1)
        scores,params=model(inp,ctx[start:start+32])
        assert scores.isfinite().all() and params.isfinite().all()
        for s,p in zip(scores,params):
            idx=s.argsort(descending=True)[:3]
            out.append(dict(scores=s.tolist(),score=float(s.max()),layers=idx.tolist(),parameters=p[idx].tolist()))
    return out
def policy():
    from dwsp_locality_train import load_model
    M.mkdir(exist_ok=True,parents=True)
    ds=dataset()
    d=load_model()
    train={};specs={};dec={}
    for tag in ['native','G']:
        model=router(d,tag=='G')
        hist,files=optimize(model,ds,tag)
        train[tag]=hist;specs.update(files)
        for v,info in files.items():
            model.restore(load_file(info['path']))
            dec[v]=actions(model,ds[0],ds[1])
            if v=='F':
                dec['S']=actions(model,ds[0],ds[1],True)
                dec['no_context']=actions(model,ds[0],torch.zeros_like(ds[1]))
                dec['no_evidence']=actions(model,torch.zeros_like(ds[0]),ds[1])
        del model
    put(P/'actions.gz',dec)
    save(P/'curves.json',train)
    return dict(peak=peak(),models=specs,actions=sha(P/'actions.gz'))
def freeze():
    spec=protocol()
    rows=testcases()
    assert sha(P/'actions.gz')==read(P/'policy.done')['actions']
    assert sha(P/'AB.json')==read(P/'decideAB.done')['hash']
    prior=read(P/'AB.json')
    acts=get(P/'actions.gz')
    limits={v:float(np.median([a['score'] for a in opts[:80]])) for v,opts in acts.items()}
    limits['B']=read(HIST/'generate.done')['threshold']['F']
    data=[]
    for i,c in enumerate(rows):
        signal=get(P/'signals'/f'{480+i}.gz')
        control=read(P/'controls'/f'{i}.json')
        assert c['case_id']==signal['id']==control['id']
        a=prior[i]['B'];a['layers']=[a['layer']]
        b=signal['old'];b['layers']=[b['layer']]
        b['natural']=b['score']>limits['B']
        rec=dict(id=c['case_id'],subject=c['subject'],target=c['new'],original=c['old'],A=a,B=b,
                 control=control['hash'],signals=sha(P/'signals'/f'{480+i}.gz'))
        for v in 'CDEFGSHI':
            source='E' if v in 'CD' else 'F' if v in 'HI' else v
            d=acts[source][80+i]
            k={'H':2,'I':3}.get(v,1)
            pr=np.array(d['parameters'][:k])
            if v=='C':pr[:]=0
            if v=='D':pr[:,8:]=0
            rec[v]=dict(layers=d['layers'][:k],score=d['score'],params=pr.tolist(),natural=d['score']>limits[source])
        rec['no_context']=acts['no_context'][i+80]['layers'][0]
        rec['no_evidence']=acts['no_evidence'][i+80]['layers'][0]
        data.append(rec)
    rng=random.Random(SEED)
    for v in V:
        for subset in [data[:200],data[200:]]:
            for rank,d in enumerate(sorted(subset,key=lambda d:-d[v]['score']),1):
                d[v].update(rank=rank,matched=rank<=len(subset)//2)
        chosen=[i for i,r in enumerate(data[:200]) if r[v]['matched']]
        for i in random.Random(SEED+18).sample(chosen,3):data[i][v]['general']=True
    ids=[i for i,d in enumerate(data[:200]) if d['F']['matched']]
    rng.shuffle(ids)
    chains=[ids[i:i+10] for i in range(0,100,10)]
    assert len(ids)==100 and not (P/'outcomes').exists()
    save(P/'decisions.json',data)
    return dict(hash=sha(P/'decisions.json'),chains=chains,cutoff=limits)
def decisions():
    assert sha(P/'decisions.json')==read(P/'freeze.done')['hash']
    return read(P/'decisions.json')


def group(m,c,d,i,ctx,norms,old):
    assert sha(P/'signals'/f'{480+i}.gz')==d['signals']
    ev=signals(m,c,norms)
    reference=torch.tensor(get(P/'signals'/f'{480+i}.gz')['feat'],device='cuda')
    assert (reference-ev[0]).abs().max()<.001
    assert sha(P/'controls'/f'{i}.safetensors')==d['control']
    control=recover(i,{'A':d['A'],'hashes':{'controls':d['control']}},'A')
    prior=evidence(m,c,norms)
    with torch.no_grad():b=old(prior,ctx[i+480])
    assert b['layer']==d['B']['layer'] and abs(float(b['strength'])-d['B']['strength'])<1e-4
    result={'A':[(control,d['A']['strength'])],'B':[(b,d['B']['strength'])]}
    for v in V[2:]:
        parts=[executor(ev,j,p) for j,p in zip(d[v]['layers'],d[v]['params'],strict=True)]
        # Share a single Frobenius budget, deliberately holding subject selection fixed.
        if len(parts)>1:
            factor=parts[0][1]/math.sqrt(sum(scale**2 for _,scale in parts))
            parts=[(e,s*factor) for e,s in parts]
        result[v]=parts
    return result
def store_patch(file,parts):
    state={}
    for j,(a,b) in enumerate(parts):
        state[f'{j}.key']=a['key'].contiguous()
        state[f'{j}.vector']=a['vector'].contiguous()
        state[f'{j}.spec']=torch.tensor([a['layer'],b],dtype=torch.float64)
    save_file(state,str(file))
    return sha(file)
def retrieve(i,v):
    r=get(P/'outcomes'/f'{i}.gz')
    if v=='F':
        # Same first factor pair as H. Only its scale differs.
        head=retrieve(i,'H')[0][0]
        assert head['layer']==r['F']['change'][0]['layer']
        return [(head,r['F']['change'][0]['strength'])]
    file=P/'patches'/f'{i}_{v}.safetensors'
    assert sha(file)==r[v]['patch']
    data=load_file(str(file),device='cuda')
    parts=[]
    for k in range(len(data)//3):
        layer,alpha=data[f'{k}.spec'].tolist()
        parts.append((dict(layer=int(layer),key=data[f'{k}.key'],vector=data[f'{k}.vector']),alpha))
    return parts
@contextmanager
def project(m,parts):
    with ExitStack() as stack:
        info=[]
        for edit,scale in parts:
            delta=stack.enter_context(applied_edit(m,edit,scale))
            assert delta['entries_changed']>0
            delta.update(layer=edit['layer'],strength=scale,active_inputs=int(edit['key'].count_nonzero()),active_outputs=int(edit['vector'].count_nonzero()))
            info.append(delta)
        yield info
def zs_score(m,c,zs):
    r=zs[c['case_id']]
    tests=[('src',r['src'].rstrip(),' '+c['new']),('rephrase',r['rephrase'].rstrip(),' '+c['new']),('loc',r['loc'].rstrip()+'?',' '+r['loc_ans'].strip())]
    return eval_prompts(m,tests,3),[]
def evaluate():
    from dwsp_cf_experiment import nkl
    fit_check()
    ds=decisions()
    folder=P/'outcomes';folder.mkdir(exist_ok=True)
    (P/'patches').mkdir(exist_ok=True)
    zs=read(Path('data/zsre_mend_eval.json'))
    ctx=contexts()
    old=Generator('F').cuda().eval()
    old.load_state_dict(load_file(read(HIST/'fitgen.done')['models']['F']['path']))
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for i,(c,d) in enumerate(zip(testcases(),ds,strict=True)):
            assert d['id']==c['case_id']
            f=folder/f'{i}.gz'
            if not f.exists():
                parts=group(m,c,d,i,ctx,norms,old)
                def measure():return cfscore(m,c) if i<200 else zs_score(m,c,zs)
                base,ref=measure()
                row=dict(id=d['id'],before=base)
                for v in V:
                    with project(m,parts[v]) as change:
                        val,dist=measure()
                        row[v]=dict(after=val,change=change,kl=nkl(ref,dist))
                        if i<200:row[v].update(outcome(base,val))
                        del dist
                    if v!='F' and ((v=='H' and d[v]['matched'] and i<200) or d[v].get('general')):
                        row[v]['patch']=store_patch(P/'patches'/f'{i}_{v}.safetensors',parts[v])
                put(f,row)
                del parts,ref
            assert get(f)['id']==d['id']
            tick(i+1,300)
    return dict(peak=peak(),subjects=300)
def scores_for(m,c):
    return cfscore(m,c,False)[0]
def sequence(replay=False):
    fit_check()
    ds=decisions()
    cases=testcases()
    sequences=read(P/'freeze.done')['chains']
    folder=P/'chains';folder.mkdir(exist_ok=True)
    drift=0.;count=0
    with GPUModels(controller=False) as m:
        activate(m)
        for j,ids in enumerate(sequences):
            for v in 'FH':
                dest=folder/f'{j}_{v}.gz'
                if not replay and dest.exists():continue
                prev_run=get(dest) if replay else None
                state=dict(version=v,ids=ids,steps={})
                start=scores_for(m,cases[ids[0]])
                with ExitStack() as stack:
                    for k,i in enumerate(ids,1):
                        assert ds[i][v]['matched']
                        parts=retrieve(i,v)
                        stack.enter_context(project(m,parts))
                        if replay and k!=10:continue
                        probes=ids[:k] if k in (1,5,10) else [i]
                        scores=[scores_for(m,cases[t]) for t in probes]
                        if k==1:
                            expected=get(P/'outcomes'/f'{i}.gz')[v]['after'][:10]
                            assert max(abs(a-b) for a,b in zip(expected,scores[0]))<1e-5
                        if replay:
                            assert ids==prev_run['ids']
                            drift=max(drift,float(np.max(np.abs(np.array(scores)-np.array(prev_run['steps']['10']['scores'])))))
                            assert drift<1e-5
                            count+=len(ids)
                        else:state['steps'][str(k)]=dict(probes=probes,scores=scores)
                assert scores_for(m,cases[ids[0]])==start
                if not replay:put(dest,state)
                print('sequence',j+1,v,'reload',replay,'peak',peak())
    return dict(peak=peak(),sequences=20,checks=count,max_drift=drift)
def reload_chains():return sequence(True)
def general():
    from dwsp_locality_mmlu import prepare,score
    fit_check()
    ds=decisions()
    items=mmlu_items()
    assert [r['id'] for r in items]==protocol()['mmlu']
    folder=P/'general';folder.mkdir(exist_ok=True)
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
            for v in V:
                if not d[v].get('general'):continue
                f=folder/f'{v}_{i}.json'
                if not f.exists():
                    with project(m,retrieve(i,v)):
                        pred=score(model,batches,letters)
                    save(f,dict(id=d['id'],pred=pred))
                assert read(f)['id']==d['id']
                k+=1;print('MMLU-Pro',k,'/',3*len(V),peak())
        assert k==3*len(V) and score(model,batches,letters)==before
    return dict(peak=peak(),count=k,restored=True)
@torch.no_grad()
def boolean():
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
    for v in 'EF':
        r=router(d)
        rec=read(P/'policy.done')['models'][v]
        assert sha(rec['path'])==rec['hash']
        r.restore(load_file(rec['path']))
        adapters[v]=r.head
    adapters['A']=deepcopy(d.head)
    adapters['A'].scorer.load_state_dict(load_file(read(P/'fit_B.json')['weights']))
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
    result={v:int(((torch.tensor(p)>=.5)==y).sum()) for v,p in scores.items()}
    put(P/'boolq.gz',dict(scores=scores,gold=y.tolist(),ids=order))
    return dict(peak=peak(),right=result)

if __name__=='__main__':
    stage=sys.argv[1]
    print('START',stage)
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    info=globals()[stage]()
    save(P/(stage+'.done'),info or {})
    print('DONE',stage,peak())
