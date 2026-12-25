"""Short, paired d1 training audit. No checkpoint writes. Copied fit6 objective for n=0,1,2."""
from milestone6_policy import *
import time,hashlib,sys,gc
def stamp():
    torch.cuda.synchronize()
    return time.monotonic()
def measure(x,c,groups,k,n,seed,graph_mode):
    model=Adapt6(seed,k)
    params=[p for p in model.parameters() if p.requires_grad]
    core=[p for p in model.model.head.parameters() if p.requires_grad]
    remaining=[p for p in params if all(p is not q for q in core)]
    opt=torch.optim.AdamW([dict(params=core,lr=.000012 if k in 'GH' else .00030),dict(params=remaining,lr=.00039)],weight_decay=.004)

    # The training subject assertion is loop invariant. Validate the whole group up front.
    assert (groups[n][0]<400).all()
    rng=torch.Generator(device='cuda').manual_seed(seed+412)
    chunks=[b for _ in range(12) for b in torch.randperm(len(groups[n][0]),generator=rng,device='cuda').split(25)]
    chunks=chunks[:44]
    assert len(chunks)==44
    cols=torch.tensor([2,4],device="cuda") if graph_mode else [2,4]
    def backward(b):
        idx,L,A,Y,R,T=[q[b] for q in groups[n]]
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
            loss=loss+.65*(z.sigmoid()-Y).square().mean()+.35*F.binary_cross_entropy_with_logits(z[:,:,cols],Y[:,:,cols])
        if n==2:
            post=model.post(model.conditioned_state(h,A))
            loss=loss+(.75 if model.consequence else .25)*F.smooth_l1_loss(post,T.sign()*T.abs().log1p())

        loss.backward()
        return loss.detach()
    def step(loss):
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        return float(loss)
    def eager(b):
        opt.zero_grad(set_to_none=True)
        return step(backward(b))
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    history=[]
    with torch.cuda.stream(stream):
        for b in chunks[:4]:history.append(eager(b))
        a=stamp()
        if graph_mode:
            fixed=chunks[4].clone()
            opt.zero_grad(set_to_none=True)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                buf=backward(fixed)
            def run(b):
                fixed.copy_(b)
                graph.replay()
                return step(buf)
        else:run=eager
        setup=stamp()
        for b in chunks[4:]:history.append(run(b))
        finish=stamp()
    vec=torch.cat([p.detach().flatten() for p in params])
    assert vec.isfinite().all()
    digest=hashlib.sha256(vec.cpu().numpy().tobytes()).hexdigest()
    record=dict(arm=k,group=n,seed=seed,graph=graph_mode,span=[a,finish],setup=[a,setup],steps=[setup,finish],loss=history,digest=digest,params=len(vec),peak=peak())
    return record,vec
def training(stage):
    torch.use_deterministic_algorithms(True)
    x,c,_,_,history,clean=p4.inputs4(False)
    groups=p4.sets4(history,clean)
    x=graph_input(x)
    node=[]
    for i in range(0,520,20):
        path=P/f'dev_{i}.npz'
        assert sha(path)==read(P/'develop6.done')['files'][i//20]
        with np.load(path) as z:node.append(z['fine'])
    node=torch.tensor(np.concatenate(node),device='cuda').float()/127
    node=((node-node[:400].mean((0,1,2)))/node[:400].std((0,1,2)).clamp_min(.001)).clamp(-5,5)
    dyn=dynamic(x,node,32)
    records=[]
    seed=2101 if stage=='train' else 2111
    for j,(k,n) in enumerate([('M',1),('G',0),('E',2),('M',0),('E',1),('G',2)]):
        pair={}
        for use in ([False,True] if (j+(stage=='traincheck'))%2==0 else [True,False]):
            gc.collect();torch.cuda.empty_cache()
            pair[use]=measure(dyn if k=='M' else x,c,groups,k,n,seed,use)
        ref,u=pair[False];new,v=pair[True]
        assert ref['loss'][:4]==new['loss'][:4]
        row=dict(original=ref,replay=new,max_param_delta=float((u-v).abs().max()),different_params=int((u!=v).sum()),
                 max_loss_delta=max(abs(a-b) for a,b in zip(ref['loss'],new['loss'])))
        records.append(row)
        print(k,n,'different parameters',row['different_params'],'max',row['max_param_delta'],'loss',row['max_loss_delta'],flush=True,file=sys.stderr)
        del pair,u,v
    return records
