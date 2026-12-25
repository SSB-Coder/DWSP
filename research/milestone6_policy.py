"""Adapt d1 on train-only outcomes. Lock exact actions, never dense model checkpoints."""
from milestone6_collect import *
import gc
def inputs6(test=True):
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
        hs=read(P/'capture6.done')['hashes']
        tt=[];rr=[];ids=[];fine=[]
        for j in range(33):
            path=P/f'trace_{480+20*j}.npz'
            assert sha(path)==hs[j]
            with np.load(path) as z:
                fine.append(z['fine']);tt.append(z['t']);rr.append(z['features']);ids.extend(json.loads(gzip.decompress(z['meta'].tobytes())))
        assert [q['id'] for q in ids]==[q['case_id'] for q in cases()]
        t=np.concatenate([t,*tt])
        extra=np.concatenate([extra,*rr])
        ctx=torch.cat([ctx,cleanctx,contexts5(P,'requests6')])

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
    assert torch.allclose(x[:520],x0) and torch.allclose(ctx[:520],c0)
    return x,ctx,raw,hist,clean,np.concatenate(fine)

def data6():
    x,c,raw,hist,clean,test=inputs6()
    groups=p4.sets4(hist,clean)
    fine=[];records=[]
    receipt=read(P/'develop6.done')
    for j,digest in enumerate(receipt['files']):
        f=P/f'dev_{j*20}.npz'
        assert sha(f)==digest
        with np.load(f) as z:
            fine.append(z['fine'])
            records.extend(json.loads(gzip.decompress(z['rows'].tobytes())))
    assert [r['index'] for r in records]==receipt['panel']
    assert all(r['id']==hist[r['index']]['id'] and r['index']<400 for r in records)
    for mode in ['sparse','direct']:
        series=[[v for v in r['trials'] if v['action']['mode']==mode] for r in records]
        def col(f):return torch.tensor([[f(t,t['action']) for t in row] for row in series],device='cuda')
        idx=torch.tensor([r['index'] for r in records],device='cuda')
        groups.append((idx,col(lambda t,a:a['layers'][0]),col(lambda t,a:action_vec(a)).float(),col(lambda t,a:labels(t)).float(),col(lambda t,a:2*t['strict']-t['harm']-.18*t['lost']-.06),col(lambda t,a:a.get('groups',[0.]*32)).float()))
    assert x.shape==(1170,24,244)
    node=torch.tensor(np.concatenate([*fine,test]),device='cuda').float()/127
    node=((node-node[:400].mean((0,1,2)))/node[:400].std((0,1,2)).clamp_min(.001)).clamp(-5,5)
    return x,c,raw,node,groups

@torch.no_grad()
def dynamic(x,node,count=32,shuffle=False):
    # Per request, connect 4 closest groups in next layer using unmodified
    # activation / reference measurements. Aggregate back to 8 parent groups.
    assert count in (16,32)
    v=node.reshape(len(x),24,count,-1,4).mean(3)
    b=v.roll(-1,1)
    distance=torch.cdist(v.flatten(0,1),b.flatten(0,1),compute_mode='donot_use_mm_for_euclid_dist').view(len(x),24,count,count)
    val,ix=distance.topk(4,largest=False)
    if shuffle:
        perm=torch.tensor(np.random.default_rng(SEED+8).permutation(count),device=x.device)
        ix=perm[ix]
    w=torch.zeros_like(distance).scatter_(-1,ix,(-val).softmax(-1))
    w[:,23]=0
    msg=(w@b).reshape(len(x),24,8,-1,4).mean(3)
    g=x[:,:,244:].reshape(len(x),24,8,6,4)
    # Keep the other five historical relations. Replace uniform structural messages.
    return torch.cat([x[:,:,:244],torch.cat([msg.unsqueeze(3),g[:,:,:,1:]],3).flatten(2)],2)

class Adapt6(GraphEditor):
    def __init__(self,seed,k):
        super().__init__(seed,'L' if k in 'FHN' else 'K')
        self.k=k
        self.consequence=k in 'JKLMN'
        self.sparse=k in 'KMN'
        self.direct=k=='L'
        torch.manual_seed(seed+771)
        layers=self.model.head.head.layers
        if k in 'GH':
            layers[-1].linear2=layers[-1].linear2.base
            self.model.head.requires_grad_(True)
        else:
            layers[0].linear2=m1.LowRank(layers[0].linear2)
            for layer in layers:layer.linear1=m1.LowRank(layer.linear1)
        self.child=nn.Linear(1024,32,device='cuda')
        self.risk=nn.Sequential(nn.Linear(1024,64),nn.GELU(),nn.Linear(64,5)).cuda()
        self.child.requires_grad_(self.sparse);self.risk.requires_grad_(self.consequence)
        self.eval()
    def forecast(self,h,a):
        z=self.conditioned_state(h,a)
        return self.predict(z)+self.risk(z) if self.consequence else self.predict(z)
    def utility(self,h,s,a):
        if self.direct:a=torch.cat([a[...,:13],torch.ones_like(a[...,13:])],-1)
        if not self.consequence:return super().utility(h,s,a)
        z=self.forecast(h,a)
        p=z.sigmoid()
        return 2*p[...,4]-1.35*p[...,2]-2.04*p[...,3]+.08*s,z
    def state3(self,x,c):
        h,s,p,q=super().state3(x,c)
        if self.sparse or self.direct:
            q=torch.cat([torch.full_like(q[...,:1],-80.),q[...,1:]],-1)
        return h,s,p,q
    def enrich(self,a,h):
        if self.sparse:
            a['mode']='sparse'
            base=torch.tensor(a['params'][0][:8],device=h.device)
            a['groups']=(base.repeat_interleave(4)+self.child(h)).detach().tolist()
        elif self.direct:
            a.update(mode='direct',fine=1.)
        return a

def fit6(k,seed,x,c,groups):
    model=Adapt6(seed,k)
    params=[p for p in model.parameters() if p.requires_grad]
    core=[p for p in model.model.head.parameters() if p.requires_grad]
    remaining=[p for p in params if all(p is not q for q in core)]
    opt=torch.optim.AdamW([dict(params=core,lr=.000012 if k in 'GH' else .00030),dict(params=remaining,lr=.00039)],weight_decay=.004)
    initial=[p.detach().clone() for p in core]
    causal=get(PAST/'causal.gz')
    assert [r['index'] for r in causal]==protocol()['train_panel']
    col=lambda key:torch.tensor([r[key] for r in causal],device='cuda')
    ii,ll,yy=col('index'),col('sites'),col('delta').abs().log1p()
    torch.manual_seed(seed+412)
    stats=[]
    for epoch in range(8):
        order=[]
        repeats=[1,2,3,1,1,3 if model.sparse else 0,4 if model.direct else 0]
        for n,reps in enumerate(repeats):
            for _ in range(reps):order.extend((n,b) for b in torch.randperm(len(groups[n][0]),device='cuda').split(25))
        order.extend((7,b) for b in torch.randperm(100,device='cuda').split(20))
        random.Random(seed+epoch).shuffle(order)
        losses=defaultdict(list)
        for n,b in order:
            if n==7:
                h=model.state3(x[ii[b]],c[ii[b]])[0]
                loss=.6*F.smooth_l1_loss(model.causes(gather_at(h,ll[b])),yy[b])
            else:
                idx,L,A,Y,R,T=[q[b] for q in groups[n]]
                assert ((idx<400)|((idx>=480)&(idx<500))).all()
                R=R-.35*Y[:,:,2]-.60*Y[:,:,3]
                h,s,ctrl,q=[gather_at(z,L) for z in model.state3(x[idx],c[idx])]
                u,z=model.utility(h,s,A)
                def noop(mat):return torch.cat([mat,torch.zeros_like(mat[:,:1])],1)
                desired=(2.5*noop(R)).softmax(1)
                pref=-(desired*F.log_softmax(noop(u)*3,1)).sum(1).mean()
                pairs=R[:,:,None]-R[:,None,:]>.8
                margin=u[:,:,None]-u[:,None,:]
                contrast=(F.softplus(-3.*margin)*pairs).sum()/pairs.sum().clamp_min(1)
                quality=F.binary_cross_entropy_with_logits(z,Y)+.25*F.binary_cross_entropy_with_logits(z[:,:,2],Y[:,:,2])
                point=F.smooth_l1_loss(s,R)
                im=(ctrl-A[...,:12]).square().mean(-1)+(.38+.62*q[...,1].sigmoid()-A[...,13]).square()
                if not (model.sparse or model.direct):
                    im=im+F.binary_cross_entropy_with_logits(q[...,0],A[...,12],reduction='none')
                if n==5:
                    im=im+(.5*(model.child(h)+ctrl[...,:8].repeat_interleave(4,dim=-1)-T).square().mean(-1))
                imitate=(im*desired[:,:-1]*(.15+.85*Y[...,4])).sum(1).mean()
                if model.direct and n!=6:imitate=0.
                loss=.42*pref+.35*contrast+quality+.2*point+.58*imitate
                if model.consequence:
                    loss=loss+.65*(z.sigmoid()-Y).square().mean()+.35*F.binary_cross_entropy_with_logits(z[:,:,[2,4]],Y[:,:,[2,4]])
                if n==2:
                    post=model.post(model.conditioned_state(h,A))
                    loss=loss+(.75 if model.consequence else .25)*F.smooth_l1_loss(post,T.sign()*T.abs().log1p())
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step();losses[n].append(float(loss.detach()))
        stats.append({n:mean(v) for n,v in losses.items()})
    drift=float(sum((a-b.detach()).square().sum() for a,b in zip(initial,core)).sqrt())
    assert drift>0 and math.isfinite(drift)
    return model,dict(loss=stats,drift=drift,head=sum(p.numel() for p in core),trainable=sum(p.numel() for p in params))

VERS='ABCDEFGHIJKLMN'
FIRST=[k+'2101' for k in VERS]
TAGS=[k+str(seed) for k in VERS for seed in (SEEDS if k!='C' else SEEDS[:1])]

def infer6(k,model,x,c,raw):
    if k=='C':return [dict(**proposal(0,[0.]*12),score=float(v[0,18])) for v in raw]
    rows=generated(model,x,c)
    if k in 'KLMN':
        with torch.no_grad():
            h=model.state3(x,c)[0]
            for j,a in enumerate(rows):model.enrich(a,h[j,a['layers'][0]])
    for r in rows:
        # Retain exact executed parameters and scores, plus compact forecast evidence.
        r.pop('scores');r.pop('initial')
        for q in ('forecast','pre_forecast'):r[q]=[round(v,6) for v in r[q]]
    return rows

def predict6(k,model,x,c,raw,ii):
    out=[]
    for b in ii.split(32):out.extend(infer6(k,model,x[b],c[b],raw[b]))
    return out

def feedback6(agents,x,c,seed):
    opt={k:torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.000025) for k,model in agents.items()}
    rows=[]
    gc.collect();torch.cuda.empty_cache()
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for step,i in enumerate(protocol()['online_panel']):
            sample=dev('train',i)
            ev=signals(m,sample,norms)
            test=compiled(m,cfrows(sample,False));before=test()
            visits={}
            for k,model in agents.items():
                torch.manual_seed(seed+step*138)
                a,lp,est,z=explore_one(model,x[i:i+1],c[i:i+1])
                a['up']=False
                with torch.no_grad():
                    h=model.state3(x[i:i+1],c[i:i+1])[0][0,a['layers'][0]]
                    model.enrich(a,h)
                t=trial6(m,sample,ev,test,before,a)
                reward=2*t['strict']-1.35*t['harm']-.255*t['lost']-.06-.02*t['delta']['entries_changed']/1e6
                advantage=(reward-est.detach()).clamp(-2,2)
                y=torch.tensor(labels(t),device='cuda',dtype=torch.float32)
                loss=-.15*advantage*lp+.8*F.binary_cross_entropy_with_logits(z,y)
                opt[k].zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),.8,error_if_nonfinite=True)
                opt[k].step()
                visits[k]=dict(**t,reward=reward,p=z.detach().sigmoid().tolist())
            assert test()==before
            rows.append(dict(index=i,id=sample['case_id'],before=before,events=visits))
            if (step+1)%32==0:print('feedback',seed,step+1,'of 256',peak())
    return rows

def train6(seed):
    fit_check()
    spec=protocol()
    x,c,raw,node,groups=data6()
    real=graph_input(x)
    adapted=dynamic(real,node,32)
    todo=torch.tensor([*range(520,1170),*range(400,480),*range(500,520)],device='cuda')
    blind=torch.tensor([520+i for i in spec['blind_panel']],device='cuda')
    forced=torch.tensor([520+i for i in spec['forced']],device='cuda')
    decisions={};stats={};heads={};pred={};controls={};agents={}
    def commit(k,model,xx):
        tag=k+str(seed)
        out=predict6(k,model,xx,c,raw,todo)
        assert len(out)==750
        for lo,hi in [(0,400),(400,600),(600,650)]:
            for r,j in enumerate(sorted(range(lo,hi),key=lambda i:-out[i]['score'])):out[j]['rank']=r+1
        decisions[tag]=out
        if model is not None:
            with torch.no_grad():
                h=model.state3(xx[blind],c[blind])[0]
                jj=torch.tensor([sites(480+i) for i in spec['blind_panel']],device='cuda')
                impact=model.causes(gather_at(h,jj)).clamp_min(0)
                j=torch.tensor([out[i]['layers'] for i in spec['blind_panel']],device='cuda')
                a=torch.tensor([[action_vec(out[i])] for i in spec['blind_panel']],device='cuda')
                post=model.post(model.conditioned_state(gather_at(h,j),a))[:,0]
                pred[tag]=dict(impact=impact.tolist(),post=post.tolist())
            if seed==2101:heads[tag]=model.model.head.cpu()
        print('locked proposals',tag,'peak',peak())
    for k in VERS:
        if k=='C' and seed!=2101:continue
        xx=x if k=='A' else adapted if k in 'IMN' else real
        if k in 'ABD':
            model=p5.restore5(dict(A='B',B='K',D='L')[k],seed)
        elif k=='C':model=None
        else:
            model,record=fit6(k,seed,xx,c,groups)
            stats[k]=record
            print('fit',k,seed,record['head'],record['drift'],peak())
        if k in 'MN':
            agents[k]=model
            controls['before'+k]=predict6(k,model,xx,c,raw,forced)
        else:commit(k,model,xx)
        del model
    del groups
    gc.collect();torch.cuda.empty_cache()
    rewards=feedback6(agents,adapted[:400],c[:400],seed)
    # Controls always use the same held-out subjects and the actual trained head.
    for mode in ('static','permute','off','384'):
        xx=real[forced].clone()
        if mode=='permute':xx=dynamic(xx,node[forced],32,True)
        if mode=='384':xx=dynamic(xx,node[forced],16)
        if mode=='off':xx[:,:,244:]=0
        controls[mode]=infer6('M',agents['M'],xx,c[forced],raw[forced])
    for k,model in agents.items():commit(k,model,adapted)
    assert set(decisions)=={tag for tag in TAGS if tag.endswith(str(seed))}
    path=P/f'decisions_{seed}.gz'
    put(path,dict(actions=decisions,controls=controls,feedback=rewards,predictions=pred,training=stats))
    print('decision hash',sha(path),path.stat().st_size)
    del x,raw,c,real,adapted,node,agents,model,decisions
    gc.collect();torch.cuda.empty_cache()
    result=dict(digest=sha(path),seed=seed)
    if seed==2101:result.update(retention=bool6(heads),bool_hash=sha(P/'boolq.gz'))
    return result
def fit61():return train6(SEEDS[0])
def fit62():return train6(SEEDS[1])
def fit63():return train6(SEEDS[2])

@torch.no_grad()
def bool6(heads):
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
    adapters={tag:hd.cuda() for tag,hd in heads.items()}
    assert len(adapters)==13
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
    for tag in FIRST:
        if tag[0] =='C':scores[tag]=scores['base']
    result={v:int(((torch.tensor(p)>=.5)==y).sum()) for v,p in scores.items()}
    put(P/'boolq.gz',dict(scores=scores,gold=y.tolist(),ids=order))
    return dict(peak=peak(),right=result,bypass=['C2101'])






