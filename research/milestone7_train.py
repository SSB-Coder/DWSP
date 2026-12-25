"""M7 head training, complete sparse action calibration and differentiable revision."""
from milestone7 import *
import gc,hashlib
def inputs7(test=True):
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
        hs=read(P/'capture7.done')['hashes']
        tt=[];rr=[];ids=[];fine=[]
        for j in range(33):
            path=P/f'trace_{480+20*j}.npz'
            assert sha(path)==hs[j]
            with np.load(path) as z:
                fine.append(z['fine']);tt.append(z['t']);rr.append(z['features']);ids.extend(json.loads(gzip.decompress(z['meta'].tobytes())))
        assert [q['id'] for q in ids]==[q['case_id'] for q in cases()]
        t=np.concatenate([t,*tt])
        extra=np.concatenate([extra,*rr])
        ctx=torch.cat([ctx,cleanctx,contexts5(P,'requests7')])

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

def data7():
    x,c,raw,hist,clean,test=inputs7()
    groups=p4.sets4(hist,clean)
    fine=[];records=[]
    receipt=read(SIX/'develop6.done')
    for j,digest in enumerate(receipt['files']):
        f=SIX/f'dev_{j*20}.npz'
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


# Each outcome head reads d1's hidden state, its original logits, the actual
# 14 parent controls, all 32 group scores, the exact support, and trace overlap.
def full_input(h,z,a,g,node):
    n=(16*a[...,13]).round().clamp(4,16)
    order=g.argsort(-1,descending=True).argsort(-1)
    support=(order<n.unsqueeze(-1)).float()
    active=support*(.25+1.5*g.sigmoid())
    return torch.cat([h*.13,z.clamp(-10,10)*.25,a,g,support,(node*active[...,None]).flatten(-2)],-1)

def train_outcome(model,H,node,group,visits,seed,contrast):
    idx,L,A,Y,_,G=group
    assert int(idx.max())<400 and G.shape[1:]==(6,32)
    # Supervise the calibrated outcome logits on six interventions per request
    # and both online visits. Contrast only within a single training request.
    def build(i,l,a,y,g):
        with torch.no_grad():
            ii=i[:,None].expand_as(l)
            h=H[ii,l]
            z=model.forecast(h,a)
            return full_input(h,z,a,g,node[ii,l]),z,y
    first=build(idx,L,A,Y,G)
    keys=['M','N']
    s=[[v['events'][k] for k in keys] for v in visits]
    col=lambda fn:torch.tensor([[fn(t) for t in r] for r in s],device='cuda')
    ids=torch.tensor([v['index'] for v in visits],device='cuda')
    assert ids.max()<400 and len(ids)==256
    second=build(ids,col(lambda t:t['action']['layers'][0]),col(lambda t:action_vec(t['action'])).float(),
                 col(labels).float(),col(lambda t:t['action']['groups']).float())
    torch.manual_seed(seed+681)
    width=first[0].shape[-1]
    net=nn.Sequential(nn.Linear(width,64),nn.GELU(),nn.Linear(64,5)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.007)
    history=[]
    for epoch in range(16):
        losses=[]
        for f,z,y in (first,second):
            for rows in torch.randperm(len(y),device='cuda').split(32):
                t=y[rows];logits=z[rows]+net(f[rows])
                loss=F.binary_cross_entropy_with_logits(logits,t)
                loss=loss+.4*F.binary_cross_entropy_with_logits(logits[...,2::2],t[...,2::2])
                if contrast:
                    score=value(logits.sigmoid())
                    benefit=value(t)
                    pos=(benefit[:,:,None]-benefit[:,None,:])>.5
                    gap=score[:,:,None]-score[:,None,:]
                    loss=loss+.50*(F.softplus(-2*gap)*pos).sum()/pos.sum().clamp_min(1)
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step();losses.append(float(loss.detach()))
        history.append(mean(losses))
    return net.eval().requires_grad_(False),history

def value(y):return 2*y[...,4]-1.35*y[...,2]-2.04*y[...,3]

def propose7(model,net,x,c,node,revise):
    with torch.no_grad():
        h,s,p,q=model.state3(x,c)
        child=model.child(h)
    _,_,a,_,_,_=model.suggest(x,c)
    a=a.detach()
    g=a[...,:8].repeat_interleave(4,dim=-1)+child
    def estimate(a,g):
        z=model.forecast(h,a)
        pred=(z+net(full_input(h,z,a,g,node))).sigmoid()
        return value(pred)+.08*s,pred
    with torch.no_grad():original,prior=estimate(a,g)
    u=original.clone();z=prior.clone()
    # Retain a revision only when its predicted utility improves.
    for _ in range(2 if revise else 0):
        aa=a.detach().requires_grad_();gg=g.detach().requires_grad_()
        da,dg=torch.autograd.grad(estimate(aa,gg)[0].sum(),(aa,gg))
        with torch.no_grad():
            na=a+.22*F.normalize(da,dim=-1)
            na[...,:12].clamp_(-2,2);na[...,12]=0;na[...,13].clamp_(.38,1.)
            ng=g+.22*F.normalize(dg,dim=-1)
            nu,nz=estimate(na,ng);mask=nu>u
            a=torch.where(mask[...,None],na,a);g=torch.where(mask[...,None],ng,g)
            u=torch.where(mask,nu,u);z=torch.where(mask[...,None],nz,z)
    assert u.isfinite().all()
    out=[]
    for i,j in enumerate(u.argmax(1).tolist()):
        l=int(original[i].argmax())
        r=as_action(j,a[i,j].tolist())
        r.update(mode='sparse',groups=g[i,j].tolist(),score=float(u[i,j]),forecast=z[i,j].tolist(),
            first_layer=l,pre_score=float(original[i,l]),pre_forecast=prior[i,l].tolist())
        out.append(r)
    return out

def train7(seed):
    fit_check()
    spec=protocol()
    x,c,raw,node,groups=data7()
    xx=dynamic(graph_input(x),node)
    agents={};stats={};heads={};pred={};decisions={}
    for k in 'MN':
        model,stats[k]=fit6(k,seed,xx,c,groups)
        agents[k]=model
        print('supervised',k,seed,stats[k]['drift'],peak())
        gc.collect();torch.cuda.empty_cache()
    sparse=groups[5]
    del groups,x
    gc.collect();torch.cuda.empty_cache()
    rewards=feedback6(agents,xx[:400],c[:400],seed)
    print('feedback',len(rewards),peak())
    todo=torch.tensor([*range(520,1170),*range(400,480),*range(500,520)],device='cuda')
    blind=torch.tensor([520+i for i in spec['blind_panel']],device='cuda')
    def commit(k,model,rows):
        assert len(rows)==750
        for lo,hi in [(0,400),(400,600),(600,650)]:
            for r,j in enumerate(sorted(range(lo,hi),key=lambda i:-rows[i]['score'])):rows[j]['rank']=r+1
        tag=k+str(seed)
        decisions[tag]=rows
        if model is not None:
            with torch.no_grad():
                h=model.state3(xx[blind],c[blind])[0]
                jj=torch.tensor([sites(480+i) for i in spec['blind_panel']],device='cuda')
                impact=model.causes(gather_at(h,jj)).clamp_min(0)
                j=torch.tensor([rows[i]['layers'] for i in spec['blind_panel']],device='cuda')
                a=torch.tensor([[action_vec(rows[i])] for i in spec['blind_panel']],device='cuda')
                post=model.post(model.conditioned_state(gather_at(h,j),a))[:,0]
                pred[tag]=dict(impact=impact.tolist(),post=post.tolist())
        print('decisions',tag,peak())
    if seed==SEEDS[0]:commit('C',None,predict6('C',None,xx,c,raw,todo))
    for k in 'MN':
        model=agents[k]
        commit('A' if k=='M' else 'B',model,predict6(k,model,xx,c,raw,todo))
        with torch.no_grad():
            H=torch.cat([model.state3(a,b)[0] for a,b in zip(xx[:400].split(32),c[:400].split(32))])
        for contrast in ([False,True] if k=='M' else [True]):
            net,history=train_outcome(model,H,node,sparse,rewards,seed,contrast)
            for label in ('H' if k=='N' else 'EG' if contrast else 'DF'):
                stats[label]=history
                out=[]
                for b in todo.split(32):out.extend(propose7(model,net,xx[b],c[b],node[b],label in 'FGH'))
                commit(label,model,out)
            del net
        del H
        if seed==SEEDS[0]:heads[k]=model.model.head.cpu()
    assert set(decisions)=={tag for tag in TAGS if tag.endswith(str(seed))}
    path=P/f'decisions_{seed}.gz'
    put(path,dict(actions=decisions,feedback=rewards,predictions=pred,training=stats))
    print('decision hash',sha(path),path.stat().st_size)
    result=dict(digest=sha(path),seed=seed)
    del decisions,model,agents,xx,c,raw,node,sparse
    gc.collect();torch.cuda.empty_cache()
    if seed==SEEDS[0]:
        result.update(retention=bool7(heads),bool_hash=sha(P/'boolq.gz'))
    return result

@torch.no_grad()
def bool7(heads):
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
    assert set(adapters)=={'M','N'}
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
        scores[tag]=scores['base' if tag[0]=='C' else 'N' if tag[0] in 'BH' else 'M']
    result={v:int(((torch.tensor(p)>=.5)==y).sum()) for v,p in scores.items()}
    put(P/'boolq.gz',dict(scores={k:scores[k] for k in ('base','M','N')},gold=y.tolist(),ids=order))
    return dict(peak=peak(),right=result,bypass=['C2101'])







stages={'fit7'+str(j+1):(lambda seed=seed:train7(seed)) for j,seed in enumerate(SEEDS)}
