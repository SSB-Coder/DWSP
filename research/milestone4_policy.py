"""M4 pre-edit trace adapters. Predictions are sealed before test interventions or edits."""
from milestone4_trace import *
import gc
def traces4(test):
    hs=read(P/'capture4.done')['hashes']
    arr=[];obs=[];extra=[]
    for i in range(0,840,20):
        if not test and 480<=i<800:continue
        path=P/f'trace_{i}.npz'
        assert sha(path)==hs[i//20]
        with np.load(path) as z:
            arr.append(z['t'])
            obs.extend(json.loads(gzip.decompress(z['meta'].tobytes())))
            if i>=480:extra.append(z['features'])
    return np.concatenate(arr),obs,np.concatenate(extra)
def inputs4(test=False):
    histories=[get(Q/f'signals/{i}.gz') for i in range(480)]
    t,obs,extra=traces4(test)
    clean=get(P/'clean.gz')
    spec=protocol()
    assert [r['id'] for r in obs]==spec['train']+spec['validation']+(spec['cf']+[v[0] for v in spec['zs']]+spec['mq'] if test else [])+[r['id'] for r in clean]
    def data(f,stage):
        assert sha(f)==read(f.parent/(stage+'.done'))['hash']
        return load_file(str(f),device='cuda')
    a=data(PRE/'detail.safetensors','rich_context')
    old=data(PRE/'context.safetensors','context')['d1'][:480].float()
    ctx=torch.cat([old[:,None],a['values'][:480].float()*a['scale'][:480]],1)
    b=data(P/'requests.safetensors','requests4')
    fresh=torch.cat([b['main'][:,None].float(),b['values'].float()*b['scale']],1)
    ctx=torch.cat([ctx,fresh if test else fresh[-40:]])
    ctx=((ctx-ctx[:400].mean(0))/ctx[:400].std(0).clamp_min(1e-5)).clamp(-4,4)
    raw=torch.cat([torch.tensor([r['feat'] for r in histories],device='cuda'),torch.tensor(extra,device='cuda').float()])
    def scale(v):return ((v-v[:400].mean((0,1)))/v[:400].std((0,1)).clamp_min(1e-4)).clamp(-5,5)
    # Learn one symmetric scaling for candidate logits, and scale differences about zero.
    v=torch.tensor(t,device='cuda').float()
    u=scale(v)
    pair=v[:400,...,16:18]
    u[...,16:18]=((v[...,16:18]-pair.mean((0,1,3),keepdim=True))/pair.std((0,1,3),keepdim=True).clamp_min(1e-4)).clamp(-5,5)
    u[...,18:20]=(v[...,18:20]/v[:400,...,18:20].square().mean((0,1),keepdim=True).sqrt().clamp_min(1e-4)).clamp(-5,5)
    x=torch.cat([scale(rich(raw)),u.flatten(2)],2)
    assert x.shape==(len(ctx),24,244) and x.isfinite().all() and ctx.isfinite().all()
    return x,ctx,raw,obs,histories,clean
def sets4(hist,clean):
    groups=defaultdict(list)
    for i,r in enumerate(hist[:400]):
        groups[0].append((i,[(t,proposal(t['layer'],t['params']),[0.]*4) for t in r['trials'][:4]]))
    for n,folder,name in [(1,PRE,'pair'),(2,P,'linked')]:
        for off in range(0,100,5):
            for r in get(folder/f'{name}_{off}.gz'):
                assert r['id']==hist[r['index']]['id']
                groups[n].append((r['index'],[(t,t['action'],[a-b for a,b in zip(t['post'],r['initial'])] if n==2 else [0.]*4) for t in r['trials']]))
    for s in SEEDS:
        for t in get(PRE/f'reward_{s}.gz')['events']:
            assert t['id']==hist[t['index']]['id'] and 0<=t['index']<400
            groups[3].append((t['index'],[(t,t['action'],[0.]*4)]))
    for i,r in enumerate(clean[:20]):
        t=r['trial']
        groups[4].append((480+i,[(t,t['action'],[0.]*4)]))
    assert [sum(len(v) for i,v in groups[k]) for k in range(5)]==[1600,2000,1000,576,20]
    def tensors(g):
        ids,rows=zip(*g)
        def col(f):return torch.tensor([[f(t,a,z) for t,a,z in row] for row in rows],device='cuda')
        return (torch.tensor(ids,device='cuda'),col(lambda t,a,z:a['layers'][0]),col(lambda t,a,z:action_vec(a)).float(),
            col(lambda t,a,z:labels(t)).float(),col(lambda t,a,z:2.*t['strict']-t['harm']-.18*t['lost']-.06),col(lambda t,a,z:z).float())
    return [tensors(groups[k]) for k in range(5)]
class TraceEditor(Editor):
    def __init__(self,seed,label):
        if label=='D':
            Policy.__init__(self,seed,'numbers')
            self.conditioned=True
            self.body=nn.Sequential(nn.Linear(244,160),nn.GELU(),nn.Linear(160,160),nn.GELU()).cuda()
            self.mods=nn.Linear(18,160,bias=False,device='cuda')
            width=160
        else:
            super().__init__(seed,'H' if label in 'XJ' else 'F')
            width=1024
            self.trace_proj=nn.Sequential(nn.Linear(192,24,bias=False),nn.Linear(24,1024,bias=False)).cuda()
        self.label=label
        self.post=nn.Linear(width,4,device='cuda')
        self.causes=nn.Linear(width,3,device='cuda')
        self.behavior=nn.Linear(width,1,device='cuda')
        mask=torch.ones(32,device='cuda')
        if label in 'EF':
            mask[12:]=0
            if label=='F':mask[16:20]=1
        self.mask=mask.repeat(6)
        self.eval()
    def state3(self,x,ctx):
        if self.numeric:
            z=self.body(x);s=self.reg(z)
            return z,s[...,0],1.85*s[...,1:].tanh(),self.choice(z)
        b,l,_=x.shape
        t=self.model.project(x[:,:,:52])+self.trace_proj(x[:,:,52:]*self.mask)
        h=torch.cat([ctx*(1+self.channel.tanh()),t],1)
        mask=torch.ones((b,l+4),dtype=torch.bool,device=h.device)
        pos=torch.arange(4,l+4,device=h.device)[None].expand(b,-1)
        seen=[]
        tap=self.model.head.scorer.register_forward_pre_hook(lambda _,a:seen.append(a[0]))
        try:s=self.model.head(h,mask,pos,mask[:,4:],torch.zeros(b,dtype=torch.long,device=h.device))
        finally:tap.remove()
        z=F.layer_norm(seen[0],(1024,))
        return z,s,1.85*self.model.control(z).tanh(),self.choice(z)
    def conditioned_state(self,h,a):
        strength=(1.3*a[...,10:11]).sigmoid()
        v=self.mods(torch.cat([a,strength,strength.square(),strength*a[...,12:14]],-1))
        return h*(1+.5*v.tanh())+v
    def forecast(self,h,a):return self.predict(self.conditioned_state(h,a))
    def partial(self,x,c,n,reverse=False):
        p=x[:,:n].clone()
        p[:,:,:52]=0
        p[:,:,116:]=0
        if reverse:
            for j in (68,100):
                p[:,:,j:j+2]=p[:,:,j:j+2].flip(2)
                p[:,:,j+2:j+4].neg_()
        # Remove every role-bearing request marker. Retain only the subject and relation marker.
        ctx=c.clone();ctx[:,[0,2,3]]=0
        z=self.state3(p,ctx)[0][:,-1]
        return self.behavior(z).flatten()
def save4(model,path):
    state={k:v.half() for k,v in model.state().items()}
    assert all(v.isfinite().all() for v in state.values())
    save_file(state,str(path))
    return dict(path=str(path),hash=sha(path))
def fit4(seed):
    x,c,_,obs,hist,clean=inputs4()
    groups=sets4(hist,clean)
    y=torch.tensor([v['actual'][0]>v['actual'][1] for v in obs[:400]],device='cuda').float()
    causal=get(P/'causal.gz')
    assert len(causal)==100 and [r['index'] for r in causal]==protocol()['train_panel']
    col=lambda k:torch.tensor([r[k] for r in causal],device='cuda')
    ii,ll,yy=col('index'),col('sites'),col('delta').abs().log1p()
    M.mkdir(exist_ok=True,parents=True)
    configs={}
    for label in 'DEFGHX':
        model=TraceEditor(seed,label)
        params=[p for p in model.parameters() if p.requires_grad]
        torch.manual_seed(seed+412)
        opt=torch.optim.AdamW(params,lr=.00048,weight_decay=.004)
        stats=[]
        for epoch in range(9):
            order=[]
            for n,repeats in enumerate([1,2,3,1,1]):
                for rep in range(repeats):
                    order.extend((n,b) for b in torch.randperm(len(groups[n][0]),device='cuda').split(25))
            order.extend((5,b) for b in torch.randperm(400,device='cuda').split(25))
            if label in 'HX':order.extend((6,b) for b in torch.randperm(100,device='cuda').split(20))
            rng=random.Random(seed+epoch)
            rng.shuffle(order)
            losses=defaultdict(list)
            for n,b in order:
                if n==5:
                    depth=rng.choice([6,12,18,23])
                    est=model.partial(x[b],c[b],depth)
                    rev=model.partial(x[b],c[b],depth,True)
                    loss=.225*(F.binary_cross_entropy_with_logits(est,y[b])+F.binary_cross_entropy_with_logits(rev,1-y[b]))
                elif n==6:
                    p=model.causes(gather_at(model.state3(x[ii[b]],c[ii[b]])[0],ll[b]))
                    loss=.6*F.smooth_l1_loss(p,yy[b])
                else:
                    idx,L,A,Y,R,T=[q[b] for q in groups[n]]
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
                    if n==2:
                        post=model.post(model.conditioned_state(h,A))
                        loss=loss+.25*F.smooth_l1_loss(post,T.sign()*T.abs().log1p())
                assert loss.isfinite()
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step();losses[n].append(float(loss.detach()))
            stats.append({k:mean(v) for k,v in losses.items()})
        path=M/f'{label}{seed}.safetensors'
        configs[label+str(seed)]=dict(**save4(model,path),epochs=stats)
        print('trained',label,seed,stats[-1],peak())
        del model,opt,params
    return dict(checkpoints=configs,peak=peak(),positives=int(y.sum()))
def fit41():return fit4(SEEDS[0])
def fit42():return fit4(SEEDS[1])
def fit43():return fit4(SEEDS[2])
def restore4(label,seed):
    if label in 'AB':return p3.restore3('G' if label=='A' else 'H',seed)
    stage='online4' if label in 'IJ' else 'fit4'+str(SEEDS.index(seed)+1)
    info=read(P/(stage+'.done'))['checkpoints'][label+str(seed)]
    assert sha(Path(info['path']))==info['hash']
    return TraceEditor(seed,dict(I='H',J='X').get(label,label)).restore(load_file(info['path']))
def online4():
    fit_check()
    x,c,*_=inputs4()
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
            for tag,base in [('I','H'),('J','X')]:
                model=restore4(base,seed)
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
                if (step+1)%16==0:print('feedback',seed,step+1,'of 64',peak())
            adapters={}
            for tag,(model,opt) in agents.items():
                dest=M/f'{tag}{seed}.safetensors'
                info=save4(model,dest)
                adapters[tag+str(seed)]=dict(**info,steps=len(ids))
            cp.update(adapters)
            put(path,dict(adapters=adapters,events=log))
            del agents,model,opt,lp,est,z,loss
            gc.collect();torch.cuda.empty_cache()
    return dict(checkpoints=cp,peak=peak())
TAGS=[k+str(s) for k in 'ABCDEFGHIJ' for s in (SEEDS if k!='C' else [SEEDS[0]])]
FIRST=[k+'2101' for k in 'ABCDEFGHIJ']
def predict4(tag,x,c,raw,model):
    if tag[0]=='C':
        return [dict(**proposal(0,[0.]*12),score=float(v[0,18]),scores=[]) for v in raw]
    return generated(model,x[:,:,:52] if tag[0] in 'AB' else x,c)
def shrink(a):
    for k in ['scores','initial','pre_forecast','forecast']:
        if k in a:a[k]=[round(v,5) for v in a[k]]
    return a
def propose4():
    assert not any((P/p).exists() for p in ('blind.gz','cf_0.gz','validation_0.gz'))
    x,c,raw,obs,_,_=inputs4(True)
    spec=protocol()
    loc=list(range(480,800))+list(range(400,480))+list(range(820,840))
    idx=torch.tensor(loc,device='cuda')
    actions=[dict() for j in loc]
    ablations={}
    swap=[int(i in random.Random(SEED+31).sample(range(200),100)) for i in range(200)]
    preds=dict(swap=swap,partial={},reverse={},impact={},shuffle={},post={})
    for tag in TAGS:
        k=tag[0]
        model=None if k=='C' else restore4(k,int(tag[1:]))
        out=[]
        for b in idx.split(32):
            out.extend(predict4(tag,x[b],c[b],raw[b],model))
        if k in 'DEFGHIJ':
            with torch.no_grad():
                preds['partial'][tag]={n:torch.cat([model.partial(x[b],c[b],n).sigmoid() for b in idx[:200].split(32)]).tolist() for n in [6,12,18,23]}
                preds['reverse'][tag]={n:torch.cat([model.partial(x[b],c[b],n,True).sigmoid() for b in idx[:200].split(32)]).tolist() for n in [6,12,18,23]}
                if k in 'HIJ':
                    jj=[i+480 for i in spec['blind_panel']]
                    sites4=torch.tensor([sites(i) for i in jj],device='cuda')
                    z=model.state3(x[jj],c[jj])[0]
                    preds['impact'][tag]=model.causes(gather_at(z,sites4)).clamp_min(0).tolist()
                    layer=torch.tensor([out[i]['layers'] for i in spec['blind_panel']],device='cuda')
                    act=torch.tensor([[action_vec(out[i])] for i in spec['blind_panel']],device='cuda')
                    preds['post'][tag]=model.post(model.conditioned_state(gather_at(z,layer),act))[:,0].tolist()
        if k=='I':
            ablations[tag]={}
            for label in ('zero request','shuffle trace','shuffle depth','no mixer','no trace','no legacy','no lens'):
                changed=[]
                for ii in torch.arange(200,device='cuda').split(32):
                    sample=x[ii+480].clone()
                    ctx=c[ii+480]
                    t=sample[:,:,52:].view(len(ii),24,6,32)
                    if label=='zero request':ctx=torch.zeros_like(ctx)
                    if label=='shuffle trace':sample[:,:,52:]=x[480+(ii+51)%200,:,52:]
                    if label=='shuffle depth':sample[:,:,52:]=sample[:,:,52:].roll(7,1)
                    if label=='no mixer':t[:,:,:,12:16]=0
                    if label=='no lens':t[:,:,:,16:20]=0
                    if label=='no trace':sample[:,:,52:]=0
                    if label=='no legacy':sample[:,:,:52]=0
                    changed+=generated(model,sample,ctx)
                top=lambda v:set(sorted(range(200),key=lambda j:-v[j]['score'])[:100])
                ablations[tag][label]=dict(layer=sum(v['layers']!=q['layers'] for v,q in zip(out[:200],changed)),selection=len(top(out)^top(changed)),strength=mean(abs(v['params'][0][10]-q['params'][0][10]) for v,q in zip(out[:200],changed)))
                if label=='shuffle trace':
                    preds['shuffle'][tag]=[shrink(q) for q in changed]
        for a,b in [(0,200),(200,300),(300,320)]:
            for rank,i in enumerate(sorted(range(a,b),key=lambda j:-out[j]['score'])):
                out[i]['rank']=rank+1
        for item,a in zip(actions,out,strict=True):item[tag]=shrink(a)
        del model
        print('committed',tag,peak())
    subjects=allcases()
    ds=[dict(id=subjects[i]['case_id'],subject=subjects[i]['subject'],old=subjects[i]['old'],new=subjects[i]['new'],arms=a) for i,a in zip(loc,actions,strict=True)]
    put(P/'actions.gz',ds)
    put(P/'predictions.gz',preds)
    return dict(actions=sha(P/'actions.gz'),predictions=sha(P/'predictions.gz'),protocol=sha(P/'protocol.json'),ablation=ablations,tags=TAGS)
def committed():
    q=read(P/'propose4.done')
    assert sha(P/'actions.gz')==q['actions'] and sha(P/'protocol.json')==q['protocol']
    return get(P/'actions.gz')
def freeze4():
    fit_check()
    rows=committed()
    pool=allcases();cs=pool[400:480]+pool[820:]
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
            print('real validation',off+4,'of 100',peak())
    cuts={}
    for tag,values in votes.items():
        # Optimize on 80 requests and 20 already-correct cases. Tie preference for fewer edits.
        opts=[]
        for threshold in [min(a for a,b in values)-.01]+[a for a,b in values]:
            kept=[b for a,b in values if a>threshold]
            opts.append((sum(kept),-len(kept),threshold))
        reward,neg,cut=max(opts)
        cuts[tag]=dict(cut=cut,kept=-neg,reward=reward,clean_edits=sum(a>cut for a,b in values[80:]))
    assert not (P/'cf_0.gz').exists()
    return dict(cuts=cuts,decision=sha(P/'propose4.done'),protocol=sha(P/'protocol.json'),peak=peak())
def locked4():
    lock=read(P/'freeze4.done')
    assert sha(P/'propose4.done')==lock['decision']
    return lock,committed()

