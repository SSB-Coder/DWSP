"""Adapt the actual d1 decision transformer and compare identically trained controls."""
from milestone2 import *
from safetensors import safe_open
from pathlib import Path
from functools import lru_cache
sys.path.insert(0,str(MODEL_DIR/'LiquidAI-d1-omni-600M'))
from encoder import DecisionHead

@lru_cache(None)
def head():
    h=DecisionHead(1024,2)
    with safe_open(str(MODEL_DIR/'LiquidAI-d1-omni-600M/model.safetensors'),framework='pt') as f:
        state={k[5:]:f.get_tensor(k) for k in f.keys() if k.startswith('head.')}
    h.load_state_dict(state,strict=True)
    return h.requires_grad_(False).eval()

def rich(x):
    # Relative activation/gradient sensitivity, cross-layer contrasts and group interference.
    sens=x[:,:,:4]+x[:,:,4:8]
    delta=sens-sens.mean(1,keepdim=True)
    step=sens-torch.cat([sens[:,:1],sens[:,:-1]],1)
    return torch.cat([x,delta,step,x[:,:,20:28]*x[:,:,28:36]],-1)

def dataset2(include_test=False):
    rows=[get(Q/f'signals/{i}.gz') for i in range(480)]
    assert [r['id'] for r in rows]==protocol()['train']+protocol()['validation']
    if include_test:
        test=sum([get(P/f'features_{k}.gz') for k in range(0,320,20)],[])
        assert [r['id'] for r in test]==protocol()['cf']+[z[0] for z in protocol()['zs']]+protocol()['mq']
        rows+=test
    x=rich(torch.tensor([r['feat'] for r in rows],device='cuda'))
    x=((x-x[:400].mean((0,1)))/x[:400].std((0,1)).clamp_min(1e-4)).clamp(-5,5)
    t=[r['trials'][:4] for r in rows[:480]]
    def field(k,dtype=torch.float32):
        return torch.tensor([[a[k] for a in trial] for trial in t],device='cuda',dtype=dtype)
    z=field('margins')
    y=torch.stack([(z[:,:,0]>0).float(),(z[:,:,1]>0).float(),field('harm'),field('lost')/8,field('strict')],2)
    return x,contexts()[:len(x)],field('layer',torch.long),field('params'),field('reward'),y

class Policy(nn.Module):
    def __init__(self,seed,variant):
        super().__init__()
        torch.manual_seed(seed)
        self.variant=variant
        self.numeric=variant=='numbers'
        self.basic=variant=='basic'
        if not self.numeric:
            h=DecisionHead(1024,2) if variant=='random' else deepcopy(head())
            torch.manual_seed(seed)
            self.model=Router(h.cuda())
            self.model.project=nn.Linear(52,1024,device='cuda')
        else:
            self.body=nn.Sequential(nn.Linear(52,160),nn.GELU(),nn.Linear(160,160),nn.GELU()).cuda()
            self.reg=nn.Linear(160,13).cuda()
        torch.manual_seed(seed+1)
        width=160 if self.numeric else 1024
        self.predict=nn.Linear(width,5,device='cuda')
        self.choice=nn.Linear(width,3,device='cuda')
        nn.init.zeros_(self.choice.weight)
        with torch.no_grad():self.choice.bias.copy_(torch.tensor([-1.,-1.5,0.],device='cuda'))
        self.eval()
    def forward(self,x,c):
        if self.basic:
            x=x.clone();x[:,:,36:]=0
        if self.numeric:
            hidden=self.body(x)
            v=self.reg(hidden)
            score=v[:,:,0];p=1.8*v[:,:,1:].tanh()
        else:
            found=[]
            token=self.model.control.register_forward_pre_hook(lambda _,a:found.append(a[0]))
            try:score,p=self.model(x,c)
            finally:token.remove()
            hidden=found[0]
        return score,p,self.predict(hidden),self.choice(hidden)
    def state(self):return {k:v.detach().cpu().clone().contiguous() for k,v in self.named_parameters() if v.requires_grad}
    def restore(self,state):
        assert set(state)=={k for k,v in self.named_parameters() if v.requires_grad}
        self.load_state_dict(state,strict=False)
        return self

def policy_rank(s,z,strong=False):
    prob=z.sigmoid()
    return .35*s+prob[:,:,4]+.18*(prob[:,:,0]+prob[:,:,1])-(1.25 if strong else .72)*prob[:,:,2]-.55*prob[:,:,3]
def gather_at(t,idx):
    return t.gather(1,idx) if t.ndim==2 else t.gather(1,idx[:,:,None].expand(-1,-1,t.shape[-1]))
def fit_one(model,ds,seed,mode,epochs):
    torch.manual_seed(seed+123)
    x,c,L,A,R,Y=ds
    params=[p for p in model.parameters() if p.requires_grad and not any(p is q for q in model.choice.parameters())]
    offline=mode in ['bandit','preserve']
    opt=torch.optim.AdamW(params,lr=.0002 if offline else .0009,weight_decay=.005)
    history=[];best=-1e10
    for epoch in range(epochs):
        losses=[]
        for b in torch.randperm(400,device='cuda').split(25):
            s,p,z,_=model(x[b],c[b])
            v=gather_at(s,L[b]);u=gather_at(p,L[b]);y=gather_at(z,L[b])
            r=R[b]
            if mode=='preserve':r=r-.8*Y[b,:,2]-1.6*Y[b,:,3]
            q=(r*1.75).softmax(1)
            reg=(u-A[b]).square().mean(-1)
            loss=-(q*v.log_softmax(1)).sum(1).mean()+.45*F.smooth_l1_loss(v,r)+.3*(q*reg).sum(1).mean()
            loss=loss+.72*F.binary_cross_entropy_with_logits(y,Y[b])
            if offline:
                adv=(r-r.mean(1,keepdim=True)).clamp(-2,2)
                loss=.6*loss-(adv*(gather_at(s.log_softmax(1),L[b])-6*reg)).mean()+.05*u.square().mean()
            assert loss.isfinite()
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step();losses.append(float(loss))
        with torch.no_grad():
            s,p,z,_=model(x[400:480],c[400:480])
            pred=gather_at(policy_rank(s,z,mode=='preserve'),L[400:])
            chosen=pred.argmax(1,keepdim=True)
            reward=float(gather_at(R[400:],chosen).mean())
            error=float((gather_at(z,L[400:]).sigmoid()-Y[400:]).square().mean())
            quality=reward-error
            history.append(dict(epoch=epoch+1,loss=mean(losses),reward=reward,brier=error,quality=quality))
            if quality>best:
                best=quality;snap=model.state();winner=epoch
    model.restore(snap)
    return dict(history=history,best=winner)
def stash(model,tag,stats,seed):
    dest=M/f'{tag}_{seed}.safetensors'
    save_file(model.state(),str(dest))
    return dict(path=str(dest),hash=sha(dest),stats=stats)
def restore_tag(tag,seed):
    result=read(P/('online.done' if tag=='online' else 'train.done'))['checkpoints'][tag+str(seed)]
    assert sha(result['path'])==result['hash']
    return Policy(seed,tag).restore(load_file(result['path']))

def train():
    M.mkdir(exist_ok=True,parents=True)
    ds=dataset2()
    cp={}
    # Matched native and random head retain identical pretrained request tokens.
    for seed in SEEDS:
        for kind in ['native','random','numbers','basic']:
            model=Policy(seed,kind)
            stats=fit_one(model,ds,seed,'supervised',10)
            cp[kind+str(seed)]=stash(model,kind,stats,seed)
            print(kind,seed,stats['history'][stats['best']],peak())
            if kind=='native':
                start=model.state()
                for mode in ['bandit','preserve']:
                    model.restore(start)
                    stats=fit_one(model,ds,seed,mode,4)
                    cp[mode+str(seed)]=stash(model,mode,stats,seed)
                    print(mode,seed,stats['history'][stats['best']],peak())
            del model
    return dict(peak=peak(),checkpoints=cp)


def up_action(m,c,j,params):
    # A different editable matrix. Compute a full-answer gradient at this layer only.
    mod=m.layers()[j].mlp.up_proj
    _,prompt,new,_=c['groups']['rewrite'][0]
    e=encode_prompt(m._tokenizer,prompt,c['subject'],new)
    tokens=e['input'];start=e['prefix_length'];inds=[start-1,e['subject']]
    tmp=[]
    def tap(layer,args,out):
        out=out.detach().requires_grad_(True)
        tmp.extend((args[0][0,inds].detach().float(),out))
        return out
    h=mod.register_forward_hook(tap)
    try:
        z=m._model(input_ids=tokens[:,:-1],use_cache=False,logits_to_keep=tokens.shape[1]-start).logits[0].float()
        obj=z.log_softmax(-1).gather(1,tokens[0,start:,None]).mean()
        grad=torch.autograd.grad(obj,tmp[1])[0][0,inds].float()
    finally:h.remove()
    p=torch.as_tensor(params,device='cuda')
    mix=.05+.9*(1.5*p[8]).sigmoid()
    a=torch.stack([1-mix,mix])
    key=a@unit(tmp[0])
    u=a@unit(grad)
    gate=(.35+1.3*p[:8].sigmoid()).repeat_interleave(256)
    v=unit(key*gate)
    vec=unit(u.sign()*u.abs().clamp_min(1e-12).pow(.12+.76*p[9].sigmoid()))
    strength=float(mod.weight.norm(dtype=torch.float32)*(.009+.045*(1.3*p[10]).sigmoid()))
    assert float(v.norm())>.99 and float(vec.norm())>.99
    return dict(key=v,vector=vec,layer=int(j),matrix='up'),strength
def materialize(m,c,ev,req):
    parts=[]
    for j,p in zip(req['layers'],req['params'],strict=True):
        e,scale=up_action(m,c,j,p) if req.get('up') else executor(ev,j,p)
        if req.get('fine'):
            # Per-coordinate sparsity controlled by the strength of the third routing output.
            key=e['key']
            n=int(len(key)*req['fine'])
            mask=torch.zeros_like(key)
            mask[key.abs().topk(n).indices]=1
            e['key']=unit(key*mask)
        parts.append((e,scale))
    factor=parts[0][1]/math.sqrt(sum(b*b for _,b in parts))
    return [(e,a*factor) for e,a in parts]
class Up:
    def __init__(self,m):self.m=m
    def matrix(self,j):return self.m.layers()[j].mlp.up_proj.weight
@contextmanager
def patch(m,parts):
    with ExitStack() as stack:
        info=[]
        for e,s in parts:
            q=Up(m) if e.get('matrix')=='up' else m
            measured=stack.enter_context(applied_edit(q,e,s))
            assert measured['entries_changed']>0
            measured.update(layer=e['layer'],matrix=e.get('matrix','down'),strength=s,inputs=int(e['key'].count_nonzero()))
            info.append(measured)
        yield info

def play(model,x,c):
    score,p,z,h=model(x,c)
    rank=policy_rank(score,z)[0]
    layer=torch.distributions.Categorical(logits=rank*2)
    j=layer.sample()
    decision=torch.distributions.Bernoulli(logits=h[0,j,:2])
    chosen=decision.sample()
    normal=torch.distributions.Normal(p[0,j],.55)
    action=normal.sample()
    noise=torch.distributions.Normal(h[0,j,2],.6)
    sparse=noise.sample()
    logp=layer.log_prob(j)+decision.log_prob(chosen).sum()+.1*normal.log_prob(action).sum()+noise.log_prob(sparse)
    req=dict(up=bool(chosen[0]),fine=.38+.36*float(sparse.sigmoid()),layers=[int(j)],params=[action.clamp(-2,2).tolist()])
    if chosen[1]:
        k=next(i for i in rank.argsort(descending=True).tolist() if i!=int(j))
        req['layers'].append(k);req['params'].append(p[0,k].tolist())
    return req,logp,z[0,j]
def online():
    # One action per seed on each training subject. Reuse unchanged Qwen measurements.
    fit_check()
    x,c,*_=dataset2()
    ids=random.Random(SEED).sample(range(400),64)
    learners=[];results={};log=[]
    for seed in SEEDS:
        mod=restore_tag('native',seed)
        params=[p for p in mod.parameters() if p.requires_grad]
        learners.append((mod,params,torch.optim.AdamW(params,lr=.000085)))
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for k,i in enumerate(ids):
            case=dev('train',i);ev=signals(m,case,norms)
            a,_=cfscore(m,case,False)
            for seed,(mod,params,opt) in zip(SEEDS,learners):
                torch.manual_seed(seed+k*357)
                req,lp,z=play(mod,x[i:i+1],c[i:i+1])
                parts=materialize(m,case,ev,req)
                with patch(m,parts) as diff:b,_=cfscore(m,case,False)
                row=dict(id=case['case_id'],seed=seed,before=a,margins=b,decision=req,change=diff,norm=sum(q['relative_l2'] for q in diff),**outcome(a,b))
                row['reward']=gain(row)
                label=torch.tensor([float(b[0]>0),float(b[1]>0),row['harm'],row['lost']/8,row['strict']],device='cuda')
                baseline=float(z[4].sigmoid().detach()-z[2].sigmoid().detach())
                loss=-(row['reward']-baseline)*lp+.25*F.binary_cross_entropy_with_logits(z,label)
                assert loss.isfinite()
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
                log.append(row)
                del parts,loss,z,lp
            if k==0:print('online peak',peak())
            tick(k+1,len(ids))
    put(P/'online.gz',log)
    for seed,(mod,_,_) in zip(SEEDS,learners):
        results['online'+str(seed)]=stash(mod,'online',{'updates':len(ids)},seed)
    return dict(peak=peak(),checkpoints=results,feedback=len(log))


MODELS=['native','random','numbers','basic','bandit','preserve','online']
TESTS=MODELS+['noRequest','shuffleRequest','rotate']
DIRECT=['native','bandit','preserve','online']
@torch.no_grad()
def infer(model,x,c,kind):
    output=[]
    for i in range(400,len(x),32):
        x0=x[i:i+32];c0=c[i:i+32]
        if kind=='rotate':x0=x0.roll(11,1)
        if kind=='noRequest':c0=c0*0
        if kind=='shuffleRequest':
            shuffled=torch.cat([c[:400],c[400:480].roll(31,0),c[480:680].roll(67,0),c[680:780].roll(41,0),c[780:].roll(7,0)])
            c0=shuffled[i:i+32]
        output.append(model(x0,c0))
    return [torch.cat(values) for values in zip(*output)]
@torch.no_grad()
def make_actions(model,ds,kind):
    x,c,l,_,r,y=ds
    s,p,z,h=infer(model,x,c,kind)
    rank=policy_rank(s,z,kind=='preserve')
    assert torch.isfinite(rank).all()
    ids=rank.argsort(1,descending=True)
    val=rank[:80].gather(1,l[400:])
    picked=val.argmax(1,keepdim=True)
    reward=float(r[400:].gather(1,picked).mean())
    # Select a single calibration temperature on validation only.
    temp=min([.65,.8,1.,1.25,1.5,2.],key=lambda t:float((gather_at(z[:80],l[400:]).div(t).sigmoid()-y[400:]).square().mean()))
    err=float((gather_at(z[:80],l[400:]).div(temp).sigmoid()-y[400:]).square().mean())
    cutoff=float(rank[:80].max(1).values.median())
    out=[]
    for i in range(80,len(s)):
        j=int(ids[i,0]);is_online=kind=='online'
        count=1+int(is_online and float(h[i,j,1])>=0)
        js=ids[i,:count]
        out.append(dict(layers=js.tolist(),params=p[i,js].tolist(),up=is_online and float(h[i,j,0])>=0,
           fine=.38+.36*float(h[i,j,2].sigmoid()) if is_online else 0,
           route=h[i,j].tolist() if is_online else [],score=float(rank[i,j]),natural=float(rank[i,j])>cutoff,
           forecast=(z[i,j]/temp).sigmoid().tolist(),scores=rank[i].tolist()))
    return out,dict(reward=reward,brier=err,quality=reward-err,cutoff=cutoff,temperature=temp)
def freeze2():
    assert not (P/'outcome_0.gz').exists()
    ds=dataset2(True)
    cs=cases()
    val={};arms={}
    for seed in SEEDS:
        for kind in TESTS:
            model=restore_tag(kind if kind in MODELS else 'native',seed)
            tag=kind+str(seed)
            arms[tag],val[tag]=make_actions(model,ds,kind)
            del model
    # Milestone 1 F, intact normalization, request tokens and controls.
    old=router(type('Holder',(),{'head':head().cuda()})())
    info=read(Q/'policy.done')['models']['F']
    assert sha(info['path'])==info['hash']
    old.restore(load_file(info['path']))
    old_act=actions(old,ds[0][:,:,:36],ds[1])
    cutoff=float(np.median([q['score'] for q in old_act[:80]]))
    arms['oldF']=[dict(layers=q['layers'][:1],params=q['parameters'][:1],up=False,fine=0,score=q['score'],natural=q['score']>cutoff,scores=q['scores']) for q in old_act[80:]]
    best=max(DIRECT,key=lambda k:mean(val[k+str(s)]['quality'] for s in SEEDS))
    champion=best+str(SEEDS[0])
    for tag,out in arms.items():
        for start,stop in [(0,200),(200,300),(300,320)]:
            for rank,i in enumerate(sorted(range(start,stop),key=lambda j:-out[j]['score'])):
                out[i].update(rank=rank+1,matched=rank<(stop-start)//2)
    rng=random.Random(SEED+13)
    suite=rng.sample(range(200),24)
    # Three baseline edits per chosen policy for MMLU-Pro. All on locked subjects.
    ids=[i for i in range(200) if arms[champion][i]['matched']]
    general=rng.sample(ids,3)
    trace=[dict(id=c['case_id'],subject=c['subject'],new=c['new'],old=c['old'],arms={v:items[i] for v,items in arms.items()}) for i,c in enumerate(cs)]
    put(P/'decisions.gz',trace)
    spec=dict(peak=peak(),models=list(arms),validation=val,champion=champion,best=best,comparison=suite,
        general=general,greedy=ids[:24],digest=sha(P/'decisions.gz'),protocol=sha(P/'protocol.json'),
        basis='Highest mean validation panel reward minus forecast error across seeds. First seed for secondary checks. The validation criterion uses logged randomized edits.',
        matched='All 31 policies on CounterFact. Transfer uses 12 direct policies and frozen F. Free decisions at validation median. MQuAKE and language checks use selected controller.',
        forecasts=['source','paraphrase','harm','severity/8','strict'])
    print('Selected using validation only',champion)
    return spec
def frozen():
    s=read(P/'freeze2.done')
    assert sha(P/'decisions.gz')==s['digest'] and sha(P/'protocol.json')==s['protocol']
    return s,get(P/'decisions.gz')

