"""Phase 30-34. The actor and action-conditioned forecast share d1 layer tokens."""
from milestone3_train import *
import gc

def clean_context():
    import dwsp_locality_train as n
    n.progress=lambda *a,**k:None
    items=get(P/'clean.gz')
    req=[]
    for t in items:
        c=swapped(dev(t['kind'],t['index']))
        prompt=c['groups']['rewrite'][0][1]
        context=f"Knowledge edit for {c['subject']}. Relation {c['relation']}. Original: {prompt} {c['old']}. Requested: {prompt} {c['new']}."
        req.extend([(context,"Should this fact change apply to a new wording without affecting related subjects?"),
              (f"{c['subject']} · {c['relation']} · {prompt}",'Which subject and relation does this request concern?'),
              (f"{prompt} {c['old']}",'Is this the original association to replace?'),
              (f"{prompt} {c['new']}",'Should this answer hold when the question is rephrased?')])
    d=n.load_model()
    v=n.features(d,req,'clean',batch_size=8)
    path=P/'clean.safetensors'
    save_file({'ctx':(v[:,1]-v[:,0]).view(32,4,1024).half().contiguous()},str(path))
    return dict(hash=sha(path))
def load_inputs(test=False):
    # The test rows are loaded only to commit predictions after all training.
    history=[get(Q/f'signals/{i}.gz') for i in range(480)]
    assert [x['id'] for x in history]==protocol()['train']+protocol()['validation']
    clean=get(P/'clean.gz')
    assert [r['kind'] for r in clean]==['train']*20+['val']*12
    f=P/'detail.safetensors';c=P/'clean.safetensors'
    assert sha(f)==read(P/'rich_context.done')['hash'] and sha(c)==read(P/'clean_context.done')['hash']
    a=load_file(str(f),device='cuda')
    extra=a['values'].float()*a['scale']
    basic=load_file(str(P/'context.safetensors'),device='cuda')['d1'].float()
    assert sha(P/'context.safetensors')==read(P/'context.done')['hash']
    context=torch.cat([basic[:,None],extra],1)
    rec=history.copy()
    if test:
        testrows=sum([get(P/f'features_{i}.gz') for i in range(0,320,20)],[])
        assert [r['id'] for r in testrows]==[q['case_id'] for q in cases()]
        rec.extend(testrows)
    context=torch.cat([context[:len(rec)],load_file(str(c),device='cuda')['ctx'].float()])
    context=((context-context[:400].mean(0))/context[:400].std(0).clamp_min(1e-5)).clamp(-4,4)
    rec.extend(clean)
    raw=torch.tensor([r['feat'] for r in rec],device='cuda')
    x=rich(raw)
    x=((x-x[:400].mean((0,1)))/x[:400].std((0,1)).clamp_min(1e-4)).clamp(-5,5)
    return x,context,raw,history,clean
def action_vec(a):
    return [*a['params'][0],float(a['up']),a['fine'] or 1.]
def labels(v):
    return [int(v['margins'][0]>0),int(v['margins'][1]>0),v['harm'],v['lost']/8,v['strict']]
def panels(history,clean):
    groups=[]
    for i,row in enumerate(history[:400]):
        groups.append((i,[(t,proposal(t['layer'],t['params'])) for t in row['trials'][:4]]))
    for off in range(0,100,5):
        for r in get(P/f'pair_{off}.gz'):
            assert r['id']==history[r['index']]['id']
            groups.append((r['index'],[(t,t['action']) for t in r['trials']]))
    for i,r in enumerate(clean[:20]):
        t=r['trial']
        groups.append((480+i,[(t,t['action'])]))
    def convert(g):
        idx,val=zip(*g)
        def col(f):return torch.tensor([[f(t,a) for t,a in r] for r in val],device='cuda')
        return (torch.tensor(idx,device='cuda'),col(lambda t,a:a['layers'][0]),col(lambda t,a:action_vec(a)).float(),
                col(lambda t,a:labels(t)).float(),col(lambda t,a:2.*t['strict']-t['harm']-.18*t['lost']-.06))
    return [convert(groups[:400]),convert(groups[400:500]),convert(groups[500:])]
class Editor(Policy):
    def __init__(self,seed,variant):
        super().__init__(seed,'random' if variant in ('H','X') else 'native')
        self.conditioned=variant!='E'
        self.channel=nn.Parameter(torch.zeros(4,1024,device='cuda'))
        self.mods=nn.Linear(18,1024,bias=False,device='cuda')
        with torch.no_grad():
            self.choice.bias.copy_(torch.tensor([-1.8,.3,0.],device='cuda'))
    def state3(self,x,ctx):
        # Four separate markers for request, relation, original and replacement.
        b=x.shape[0]
        h=torch.cat([ctx*(1+self.channel.tanh()),self.model.project(x)],1)
        mask=torch.ones((b,28),dtype=torch.bool,device=h.device)
        pos=torch.arange(4,28,device=h.device)[None].expand(b,-1)
        seen=[]
        tap=self.model.head.scorer.register_forward_pre_hook(lambda _,a:seen.append(a[0]))
        try:s=self.model.head(h,mask,pos,mask[:,4:],torch.zeros(b,dtype=torch.long,device=h.device))
        finally:tap.remove()
        z=F.layer_norm(seen[0],(1024,))
        return z,s,1.85*self.model.control(z).tanh(),self.choice(z)
    def forecast(self,h,a):
        if not self.conditioned:return self.predict(h)
        # Input includes executor parameters, matrix, density and nonlinear dose interactions.
        strength=(1.3*a[...,10:11]).sigmoid()
        d=torch.cat([a,strength,strength.square(),strength*a[...,12:14]],-1)
        v=self.mods(d)
        return self.predict(h*(1+.5*v.tanh())+v)
    def utility(self,h,s,a):
        logits=self.forecast(h,a)
        p=logits.sigmoid()
        return 2*p[...,4]-.93*p[...,2]-.98*p[...,3]+.15*s,logits
    def suggest(self,x,c):
        with torch.no_grad():
            h,s,p,q=self.state3(x,c)
            a=torch.cat([p,(q[...,0:1]>0).float(),.38+.62*q[...,1:2].sigmoid()],-1)
            initial=a.clone()
            u0,z0=self.utility(h,s,a)
        # Two differentiable revisions, only with the learned d1 outcome estimate.
        if self.conditioned:
            for _ in range(2):
                with torch.enable_grad():
                    a.requires_grad_()
                    grad=torch.autograd.grad(self.utility(h,s,a)[0].sum(),a)[0]
                with torch.no_grad():
                    a=a.detach()
                    delta=.16*grad/(grad.norm(dim=-1,keepdim=True)+1e-6)
                    a[...,:12]=(a[...,:12]+delta[...,:12]).clamp(-2,2)
                    a[...,13]=(a[...,13]+delta[...,13]).clamp(.38,1.)
        with torch.no_grad():
            u,z=self.utility(h,s,a)
            assert u.isfinite().all()
            return u,z,a,initial,u0,z0
def as_action(j,v):
    return proposal(j,v[:12],v[12]>.5,v[13])
def generated(model,x,c):
    u,z,a,initial,u0,z0=model.suggest(x,c)
    out=[]
    for i,j in enumerate(u.argmax(1).tolist()):
        b=as_action(j,a[i,j].tolist())
        b.update(score=float(u[i,j]),scores=u[i].tolist(),forecast=z[i,j].sigmoid().tolist(),
            initial=initial[i,j].tolist(),pre_score=float(u0[i,j]),pre_forecast=z0[i,j].sigmoid().tolist(),first_layer=int(u0[i].argmax()))
        out.append(b)
    return out


def train3():
    check=read(P/'collect3.done')
    assert check['paired']>=20,'Insufficient paired variation. Expand on additional train-only subjects.'
    x,c,_,history,clean=load_inputs()
    groups=panels(history,clean)
    M.mkdir(exist_ok=True,parents=True)
    configs={}
    for seed in SEEDS:
        for label in ('E','F','X'):
            model=Editor(seed,label)
            params=[p for p in model.parameters() if p.requires_grad]
            torch.manual_seed(seed+412)
            opt=torch.optim.AdamW(params,lr=.00055,weight_decay=.004)
            stats=[]
            for epoch in range(12):
                # Oversample the controlled dose panels. Include the no-op as a zero-utility alternative.
                order=[]
                for n,repeats in enumerate([1,3,1]):
                    for rep in range(repeats):
                        order.extend((n,b) for b in torch.randperm(len(groups[n][0]),device='cuda').split(20))
                random.Random(seed+epoch).shuffle(order)
                losses=[]
                for n,b in order:
                    idx,L,A,Y,R=[q[b] for q in groups[n]]
                    h,s,ctrl,q=model.state3(x[idx],c[idx])
                    h=gather_at(h,L);s=gather_at(s,L);ctrl=gather_at(ctrl,L);q=gather_at(q,L)
                    u,z=model.utility(h,s,A)
                    def noop(mat):return torch.cat([mat,torch.zeros_like(mat[:,:1])],1)
                    desired=(2.5*noop(R)).softmax(1)
                    pref=-(desired*F.log_softmax(noop(u)*3,1)).sum(1).mean()
                    # Within-subject preference, including strength contrasts at the same layer.
                    pairs=R[:,:,None]-R[:,None,:]>.8
                    margin=u[:,:,None]-u[:,None,:]
                    contrast=(F.softplus(-3.*margin)*pairs).sum()/pairs.sum().clamp_min(1)
                    quality=F.binary_cross_entropy_with_logits(z,Y)
                    point=F.smooth_l1_loss(s,R)
                    # Imitate strict actions and favor sparse, safe doses when evidence is weak.
                    im=(ctrl-A[...,:12]).square().mean(-1)+F.binary_cross_entropy_with_logits(q[...,0],A[...,12],reduction='none')+(.38+.62*q[...,1].sigmoid()-A[...,13]).square()
                    imitate=(im*desired[:,:-1]*(.15+.85*Y[...,4])).sum(1).mean()
                    loss=.42*pref+.35*contrast+quality+.20*point+.58*imitate
                    assert loss.isfinite()
                    opt.zero_grad(set_to_none=True);loss.backward()
                    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                    opt.step();losses.append([float(y.detach()) for y in (loss,quality,contrast,imitate)])
                stats.append(np.mean(losses,0).tolist())
            path=M/f'{label}{seed}.safetensors'
            save_file(model.state(),str(path))
            configs[label+str(seed)]=dict(path=str(path),hash=sha(path),epochs=stats)
            print('trained',label,seed,stats[-1],peak())
            del model,opt,params
    return dict(checkpoints=configs,peak=peak())
def restore3(label,seed):
    if label in 'ABD':return p2.restore_tag(dict(A='native',B='random',D='numbers')[label],seed)
    info=read(P/('online3.done' if label in 'GH' else 'train3.done'))['checkpoints'][label+str(seed)]
    assert sha(Path(info['path']))==info['hash']
    return Editor(seed,label).restore(load_file(info['path']))
def explore_one(model,x,c):
    h,s,p,q=model.state3(x,c)
    prior=torch.cat([p,(q[...,0:1]>0).float(),.38+.62*q[...,1:2].sigmoid()],-1)
    u,_=model.utility(h,s,prior)
    dist=torch.distributions.Categorical(logits=4*u[0])
    j=dist.sample()
    dp=torch.distributions.Normal(p[0,j],.42)
    da=torch.distributions.Bernoulli(logits=q[0,j,0])
    df=torch.distributions.Normal(q[0,j,1],.55)
    a=dp.sample();up=da.sample();density=df.sample()
    vec=torch.cat([a.clamp(-2,2),up.reshape(1),(.38+.62*density.sigmoid()).reshape(1)])
    lp=dist.log_prob(j)+.08*dp.log_prob(a).sum()+.25*da.log_prob(up)+.15*df.log_prob(density)
    utility,z=model.utility(h[0,j],s[0,j],vec)
    return as_action(j,vec.tolist()),lp,utility,z
def online3():
    fit_check()
    x,c,*_=load_inputs()
    ids=protocol()['online_panel']
    cp={}
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for seed in SEEDS:
            path=P/f'reward_{seed}.gz'
            if path.exists():
                cp.update(get(path)['adapters'])
                continue
            agents={};log=[]
            for tag,base in [('G','F'),('H','X')]:
                model=restore3(base,seed)
                agents[tag]=(model,torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],lr=.000055))
            for step,i in enumerate(ids):
                sample=dev('train',i)
                obs=signals(m,sample,norms)
                test=compiled(m,cfrows(sample,False));a=test()
                for tag,(model,opt) in agents.items():
                    torch.manual_seed(seed+step*138)
                    req,lp,est,z=explore_one(model,x[i:i+1],c[i:i+1])
                    t=row_for(m,sample,obs,test,a,req)
                    reward=2*t['strict']-t['harm']-.18*t['lost']-.06
                    advantage=(reward-est.detach()).clamp(-2,2)
                    loss=-.3*advantage*lp+.68*F.binary_cross_entropy_with_logits(z,torch.tensor(labels(t),device='cuda',dtype=torch.float32))
                    opt.zero_grad(set_to_none=True);loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),.8,error_if_nonfinite=True)
                    opt.step()
                    log.append(dict(**t,id=sample['case_id'],index=i,model=tag,before=a,feedback=reward,forecast=z.detach().sigmoid().tolist()))
                assert test()==a
                if (step+1)%16==0:print('feedback',seed,step+1,'of 96',peak())
            adapters={}
            for tag,(model,opt) in agents.items():
                dest=M/f'{tag}{seed}.safetensors'
                save_file(model.state(),str(dest))
                adapters[tag+str(seed)]=dict(path=str(dest),hash=sha(dest),steps=len(ids))
            cp.update(adapters)
            put(path,dict(adapters=adapters,events=log))
            del agents,model,opt,lp,est,z,loss
            gc.collect();torch.cuda.empty_cache()
    return dict(checkpoints=cp,peak=peak())


TAGS=[k+str(s) for k in 'ABCDEFGH' for s in (SEEDS if k!='C' else [SEEDS[0]])]
FIRST=[k+'2101' for k in 'ABCDEFGH']
def predict_all(tag,x,c,raw,model):
    k=tag[0]
    if k=='C':
        return [dict(**proposal(0,[0.]*12),score=float(v[0,18]),scores=[]) for v in raw]
    if k in 'EFGH':
        return generated(model,x,c)
    with torch.no_grad():
        old=dict(A='native',B='random',D='numbers')[k]+tag[1:]
        t=read(LAST/'freeze2.done')['validation'][old]['temperature']
        s,p,z,_=model(x,c[:,0].contiguous())
        score=policy_rank(s,z)
        return [dict(**proposal(j,p[i,j].tolist()),score=float(score[i,j]),scores=score[i].tolist(),forecast=(z[i,j]/t).sigmoid().tolist()) for i,j in enumerate(score.argmax(1).tolist())]
def propose3():
    # Once, after all training. No test score is available to any controller.
    assert not (P/'cf_0.gz').exists()
    x,c,raw,_,_=load_inputs(True)
    spec=protocol()
    loc=list(range(480,800))+[400+i for i in spec['val_panel']]+list(range(820,832))
    idx=torch.tensor(loc,device='cuda')
    actions=[dict() for j in loc]
    # Interventions on identical weights, saved only as summary changes.
    ablations={}
    for tag in TAGS:
        model=None if tag[0]=='C' else restore3(tag[0],int(tag[1:]))
        out=[]
        for b in idx.split(32):
            out.extend(predict_all(tag,x[b],c[b],raw[b],model))
        if tag[0] in 'EFGH':
            ablations[tag]={}
            for label in ('zero','shuffle','position'):
                changed=[]
                for ii in torch.arange(200,device='cuda').split(32):
                    sample=x[ii+480].clone()
                    if label=='position':sample[:,:,17]=0
                    ctx=c[ii+480] if label=='position' else torch.zeros_like(c[ii+480]) if label=='zero' else c[480+(ii+51)%200]
                    changed+=generated(model,sample,ctx)
                top=lambda v:set(sorted(range(200),key=lambda j:-v[j]['score'])[:100])
                ablations[tag][label]=dict(layer=sum(v['layers']!=q['layers'] for v,q in zip(out[:200],changed)),selection=len(top(out)^top(changed)),strength=mean(abs(v['params'][0][10]-q['params'][0][10]) for v,q in zip(out[:200],changed)))
        for a,b in [(0,200),(200,300),(300,320)]:
            for rank,i in enumerate(sorted(range(a,b),key=lambda j:-out[j]['score'])):
                out[i]['rank']=rank+1
        for item,a in zip(actions,out,strict=True):item[tag]=a
        del model
        print('committed',tag,peak())
    subjects=cases()+[dev('val',i) for i in spec['val_panel']]+[swapped(dev('val',r['index'])) for r in get(P/'clean.gz')[20:]]
    ds=[dict(id=s['case_id'],subject=s['subject'],old=s['old'],new=s['new'],arms=a) for s,a in zip(subjects,actions,strict=True)]
    put(P/'actions.gz',ds)
    return dict(actions=sha(P/'actions.gz'),protocol=sha(P/'protocol.json'),ablation=ablations,tags=TAGS)
def committed():
    q=read(P/'propose3.done')
    assert sha(P/'actions.gz')==q['actions'] and sha(P/'protocol.json')==q['protocol']
    return get(P/'actions.gz')
def freeze3():
    fit_check()
    rows=committed()
    cs=[dev('val',i) for i in protocol()['val_panel']]+[swapped(dev('val',r['index'])) for r in get(P/'clean.gz')[20:]]
    votes={tag:[] for tag in TAGS}
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for off in range(0,len(cs),4):
            path=P/f'validation_{off}.gz'
            if not path.exists():
                block=[]
                for i in range(off,off+4):
                    c=cs[i]
                    assert c['case_id']==rows[320+i]['id']
                    ev=signals(m,c,norms)
                    trial=compiled(m,cfrows(c,False))
                    a=trial();o={}
                    for tag in TAGS:
                        acts=materialize(m,c,ev,rows[320+i]['arms'][tag])
                        with patch(m,acts) as delta:b=trial()
                        o[tag]=dict(after=b,change=delta,**outcome(a,b))
                    assert trial()==a
                    block.append(dict(id=c['case_id'],before=a,events=o))
                put(path,block)
            for i,rec in enumerate(get(path),off):
                for tag,t in rec['events'].items():
                    votes[tag].append((rows[320+i]['arms'][tag]['score'],2*t['strict']-t['harm']-.18*t['lost']-.06))
            print('real validation',off+4,'of 44',peak())
    cuts={}
    for tag,values in votes.items():
        # Optimize on 32 requests and 12 already-correct cases. Tie preference for fewer edits.
        opts=[]
        for threshold in [min(a for a,b in values)-.01]+[a for a,b in values]:
            kept=[b for a,b in values if a>threshold]
            opts.append((sum(kept),-len(kept),threshold))
        reward,neg,cut=max(opts)
        cuts[tag]=dict(cut=cut,kept=-neg,reward=reward,clean_edits=sum(a>cut for a,b in values[32:]))
    assert not (P/'cf_0.gz').exists()
    return dict(cuts=cuts,decision=sha(P/'propose3.done'),protocol=sha(P/'protocol.json'),peak=peak())
def locked3():
    lock=read(P/'freeze3.done')
    assert sha(P/'propose3.done')==lock['decision']
    return lock,committed()

