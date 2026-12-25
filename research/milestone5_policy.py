"""Fixed sparse message passing. Policy heads control the actual edits."""
from milestone5_graph import *
def inputs5(test=False):
    x0,c0,raw0,meta,hist,clean=p4.inputs4(False)
    # Independently verify the old development tensors. No old test subjects enter these arrays.
    assert [t['id'] for t in hist]==protocol()['train']+protocol()['validation']
    if not test:return x0,c0,raw0,hist,clean
    t,obs,extra=p4.traces4(False)
    a=load_file(str(PRE/'detail.safetensors'),device='cuda')
    old=load_file(str(PRE/'context.safetensors'),device='cuda')['d1'][:480].float()
    ctx=torch.cat([old[:,None],a['values'][:480].float()*a['scale'][:480]],1)
    def contexts5(folder,stage):
        f=folder/'requests.safetensors'
        assert sha(f)==read(folder/(stage+'.done'))['hash']
        b=load_file(str(f),device='cuda')
        return torch.cat([b['main'][:,None].float(),b['values'].float()*b['scale']],1)
    cleanctx=contexts5(PAST,'requests4')[-40:]
    if test:
        hs=read(P/'capture5.done')['hashes']
        tt=[];rr=[];ids=[]
        for j in range(16):
            path=P/f'trace_{480+20*j}.npz'
            assert sha(path)==hs[j]
            with np.load(path) as z:
                tt.append(z['t']);rr.append(z['features']);ids.extend(json.loads(gzip.decompress(z['meta'].tobytes())))
        assert [q['id'] for q in ids]==[q['case_id'] for q in cases()]
        t=np.concatenate([t[:480],*tt,t[480:]])
        extra=np.concatenate([*rr,extra])
        ctx=torch.cat([ctx,contexts5(P,'requests5')])
    ctx=torch.cat([ctx,cleanctx])
    histories=hist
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
    assert torch.allclose(x[:480],x0[:480]) and torch.allclose(ctx[:480],c0[:480])
    return x,ctx,raw,hist,clean
def edges5(mode):
    f=P/'graphs.npz'
    assert sha(f)==read(P/'graph5.done')['digest']
    with np.load(f) as z:
        ix=torch.tensor(z['dst'],device='cuda').long()
        w=torch.tensor(z['weight'],device='cuda')
    if mode=='scramble':
        perm=torch.tensor(np.random.default_rng(SEED+47).permutation(192),device='cuda')
        ix=perm[ix]
    g=torch.zeros((6,192,192),device='cuda').scatter_(2,ix,w)
    if mode=='isolated':g=torch.eye(192,device='cuda')[None].expand_as(g)
    return g
def graph_input(x,mode='real'):
    g=edges5(mode)
    # Per node: subject activation, prompt activation, weighted contribution and reference energy.
    node=torch.stack([x[:,:,52:60],x[:,:,84:92],x[:,:,108:116],x[:,:,28:36]],-1).reshape(len(x),192,4)
    msg=torch.einsum('rij,bjf->birf',g,node).reshape(len(x),24,8,6,4)
    return torch.cat([x,msg.flatten(2)],-1)
class GraphEditor(TraceEditor):
    def __init__(self,seed,label):
        super().__init__(seed,'D' if label=='D' else 'X' if label=='L' else 'G')
        self.label=label
        torch.manual_seed(seed+99)
        if label=='D':
            self.body[0]=nn.Linear(436,160,device='cuda')
        else:
            self.message=nn.Sequential(nn.Linear(192,16,bias=False),nn.Linear(16,1024,bias=False)).cuda()
            mask=torch.ones(8,6,4,device='cuda')
            if label in 'EFGHIJ':
                mask.zero_();mask[:,'EFGHIJ'.index(label)]=math.sqrt(6)
            self.edge_mask=mask.flatten()
        self.eval()
    def state3(self,x,ctx):
        if self.numeric:
            z=self.body(x);s=self.reg(z)
            return z,s[...,0],1.85*s[...,1:].tanh(),self.choice(z)
        b,l,_=x.shape
        t=self.model.project(x[:,:,:52])+self.trace_proj(x[:,:,52:244])+self.message(x[:,:,244:]*self.edge_mask)
        h=torch.cat([ctx*(1+self.channel.tanh()),t],1)
        mask=torch.ones((b,l+4),dtype=torch.bool,device=h.device)
        pos=torch.arange(4,l+4,device=h.device)[None].expand(b,-1)
        seen=[]
        tap=self.model.head.scorer.register_forward_pre_hook(lambda _,a:seen.append(a[0]))
        try:s=self.model.head(h,mask,pos,mask[:,4:],torch.zeros(b,dtype=torch.long,device=h.device))
        finally:tap.remove()
        z=F.layer_norm(seen[0],(1024,))
        return z,s,1.85*self.model.control(z).tanh(),self.choice(z)

    def utility(self,h,s,a):
        logits=self.forecast(h,a)
        p=logits.sigmoid()
        return 2*p[...,4]-1.30*p[...,2]-1.45*p[...,3]+.15*s,logits

def fit5(seed):
    x,c,_,hist,clean=inputs5()
    x=graph_input(x)
    groups=p4.sets4(hist,clean)
    causal=get(PAST/'causal.gz')
    assert len(causal)==100 and [r['index'] for r in causal]==protocol()['train_panel']
    col=lambda k:torch.tensor([r[k] for r in causal],device='cuda')
    ii,ll,yy=col('index'),col('sites'),col('delta').abs().log1p()
    M.mkdir(exist_ok=True,parents=True)
    configs={}
    for label in 'DEFGHIJKL':
        model=GraphEditor(seed,label)
        params=[p for p in model.parameters() if p.requires_grad]
        torch.manual_seed(seed+412)
        opt=torch.optim.AdamW(params,lr=.00048,weight_decay=.004)
        stats=[]
        for epoch in range(8):
            order=[]
            for n,repeats in enumerate([1,2,3,1,1]):
                for rep in range(repeats):
                    order.extend((n,b) for b in torch.randperm(len(groups[n][0]),device='cuda').split(25))
            order.extend((6,b) for b in torch.randperm(100,device='cuda').split(20))
            rng=random.Random(seed+epoch)
            rng.shuffle(order)
            losses=defaultdict(list)
            for n,b in order:
                if n==6:
                    p=model.causes(gather_at(model.state3(x[ii[b]],c[ii[b]])[0],ll[b]))
                    loss=.6*F.smooth_l1_loss(p,yy[b])
                else:
                    idx,L,A,Y,R,T=[q[b] for q in groups[n]]
                    R=R-.35*Y[:,:,2]-.60*Y[:,:,3]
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
                    quality=F.binary_cross_entropy_with_logits(z,Y)+.25*F.binary_cross_entropy_with_logits(z[:,:,2],Y[:,:,2])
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
        path=M/f'sup_{label}{seed}.safetensors'
        configs[label+str(seed)]=dict(**save4(model,path),epochs=stats)
        print('trained',label,seed,stats[-1],peak())
        del model,opt,params
    return dict(checkpoints=configs,peak=peak())
def fit51():return fit5(SEEDS[0])
def fit52():return fit5(SEEDS[1])
def fit53():return fit5(SEEDS[2])
def restore5(label,seed,supervised=False):
    if label in 'AB':return p4.restore4({'A':'I','B':'E'}[label],seed)
    stage='online5' if label in 'KL' and not supervised else 'fit5'+str(SEEDS.index(seed)+1)
    info=read(P/(stage+'.done'))['checkpoints'][label+str(seed)]
    assert sha(Path(info['path']))==info['hash']
    return GraphEditor(seed,label).restore(load_file(info['path']))
def online5():
    fit_check()
    x,c,*_=inputs5()
    x=graph_input(x)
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
            for tag,base in [('K','K'),('L','L')]:
                model=restore5(base,seed,True)
                agents[tag]=(model,torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],lr=.000055))
            for step,i in enumerate(ids):
                sample=dev('train',i)
                obs=signals(m,sample,norms)
                test=compiled(m,cfrows(sample,False));a=test()
                for tag,(model,opt) in agents.items():
                    torch.manual_seed(seed+step*138)
                    req,lp,est,z=explore_one(model,x[i:i+1],c[i:i+1])
                    t=row_for(m,sample,obs,test,a,req)
                    reward=2*t['strict']-1.35*t['harm']-.255*t['lost']-.06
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
TAGS=[k+str(s) for k in 'ABCDEFGHIJKL' for s in (SEEDS if k!='C' else [SEEDS[0]])]
FIRST=[k+'2101' for k in 'ABCDEFGHIJKL']
def predict5(tag,x,c,raw,model):
    if tag[0]=='C':
        return [dict(**proposal(0,[0.]*12),score=float(v[0,18]),scores=[]) for v in raw]
    return generated(model,x[:,:,:244] if tag[0] in 'AB' else x,c)
def shrink(a):
    for k in ['scores','initial','pre_forecast','forecast']:
        if k in a:a[k]=[round(v,5) for v in a[k]]
    return a

def propose5():
    assert not any((P/p).exists() for p in ('blind.gz','cf_0.gz','validation_0.gz'))
    base,c,raw,_,_=inputs5(True)
    x=graph_input(base)
    spec=protocol()
    loc=list(range(480,800))+list(range(400,480))+list(range(820,840))
    idx=torch.tensor(loc,device='cuda')
    actions=[dict() for j in loc]
    ablations={}
    preds=dict(impact={},shuffle={},post={})
    for tag in TAGS:
        k=tag[0]
        model=None if k=='C' else restore5(k,int(tag[1:]))
        out=[]
        for b in idx.split(32):
            out.extend(predict5(tag,x[b],c[b],raw[b],model))
        if k in 'DEFGHIJKL':
            with torch.no_grad():
                jj=[i+480 for i in spec['blind_panel']]
                sites4=torch.tensor([sites(i) for i in jj],device='cuda')
                z=model.state3(x[jj],c[jj])[0]
                preds['impact'][tag]=model.causes(gather_at(z,sites4)).clamp_min(0).tolist()
                layer=torch.tensor([out[i]['layers'] for i in spec['blind_panel']],device='cuda')
                act=torch.tensor([[action_vec(out[i])] for i in spec['blind_panel']],device='cuda')
                preds['post'][tag]=model.post(model.conditioned_state(gather_at(z,layer),act))[:,0].tolist()
        if k=='K':
            ablations[tag]={}
            for label in ('scramble','isolated','zero','no request'):
                changed=[]
                original=base[480:680]
                sample=graph_input(original,label if label in ('scramble','isolated') else 'real')
                if label=='zero':sample[:,:,244:]=0
                ctx=c[480:680]
                if label=='no request':ctx=torch.zeros_like(ctx)
                for ii in torch.arange(200,device='cuda').split(32):
                    changed+=generated(model,sample[ii],ctx[ii])
                top=lambda v:set(sorted(range(200),key=lambda j:-v[j]['score'])[:100])
                ablations[tag][label]=dict(layer=sum(v['layers']!=q['layers'] for v,q in zip(out[:200],changed)),selection=len(top(out)^top(changed)),strength=mean(abs(v['params'][0][10]-q['params'][0][10]) for v,q in zip(out[:200],changed)))
                if label in ('scramble','isolated'):
                    preds['shuffle'][tag+'_'+label]={str(i):shrink(changed[i]) for i in spec['forced']}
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
    q=read(P/'propose5.done')
    assert sha(P/'actions.gz')==q['actions'] and sha(P/'protocol.json')==q['protocol']
    return get(P/'actions.gz')
def freeze5():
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
                    votes[tag].append((rows[320+i]['arms'][tag]['score'],2*t['strict']-1.35*t['harm']-.255*t['lost']-.06))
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
    return dict(cuts=cuts,decision=sha(P/'propose5.done'),protocol=sha(P/'protocol.json'),peak=peak())
def locked5():
    lock=read(P/'freeze5.done')
    assert sha(P/'propose5.done')==lock['decision']
    return lock,committed()


