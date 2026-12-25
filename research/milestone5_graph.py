"""Six training-only graphs over down-projection groups. Query features never include hidden probes."""
from milestone5 import *
@torch.no_grad()
def intervene5(m,c,layer):
    # Row 0 and row 9 are identical controls, rows 1..8 each suppress one group.
    ids,_,target=prompt(m,c)
    response=[]
    def source(mod,args):
        v=args[0].clone()
        for j in range(8):v[j+1,-1,j*768:(j+1)*768]=0
        return (v,)
    def downstream(mod,args):
        v=args[0][:,-1].float().reshape(10,8,768)
        d=(v[1:9]-v[:1]).norm(dim=-1)/v[:1].norm(dim=-1).clamp_min(1.e-6)
        response.append(d)
    with ExitStack() as stack:
        stack.callback(m.layers()[layer].mlp.down_proj.register_forward_pre_hook(source).remove)
        for l in m.layers()[layer+1:]:stack.callback(l.mlp.down_proj.register_forward_pre_hook(downstream).remove)
        h=block(m)(input_ids=ids.expand(10,-1).contiguous(),use_cache=False).last_hidden_state
    z=F.linear(h[:,-1],m._model.lm_head.weight[target]).float()
    margin=z[:,0]-z[:,1]
    assert margin[0]==margin[9]
    effect=torch.zeros(8,192,device='cuda')
    if response:effect[:,8*(layer+1):]=torch.cat(response,dim=1)
    return effect,margin[1:9]-margin[0]
def graph5():
    fit_check()
    spec=protocol()
    assert not (P/'actions.gz').exists()
    subjects=spec['graph_panel'];assert max(subjects)<400 and len(set(subjects))==192
    grad=[];activ=[];risk=[];delta=[];effects=[]
    with GPUModels(controller=False) as m:
        activate(m)
        # Compare down-projection column centroids in the shared residual coordinate system.
        centroids=torch.cat([m.matrix(i).float().reshape(-1,8,768).mean(-1).T for i in range(24)])
        for j,i in enumerate(subjects):
            c=dev('train',i);assert c['case_id']==spec['train'][i]
            x,y=m1.loggrad(m,c,c['groups']['rewrite'][0])
            u=x[:,0].reshape(24,8,768)
            v=m1.references(m,c).reshape(24,2,8,768)
            # Local derivative of log probability wrt a channel group's multiplicative gate.
            deriv=torch.stack([m.matrix(k).float().T @ y[k,0] for k in range(24)]).reshape_as(u)
            grad.append(torch.asinh((deriv*u).sum(-1)).flatten())
            activ.append(u.norm(dim=-1).clamp_min(1e-6).log().flatten())
            risk.append(F.cosine_similarity(v,u[:,None],dim=-1).abs().amax(1).flatten())
            effect,change=intervene5(m,c,j%24)
            effects.append(effect);delta.append(change)
            if j==0:
                a,b=intervene5(m,c,j%24)
                assert torch.equal(effect,a) and torch.equal(change,b)
            if (j+1)%24==0:print('graph subjects',j+1,'/ 192',peak())
    def sim(u):
        u=F.normalize(u,dim=1)
        return u@u.T
    def corr(rows):
        v=torch.stack(rows).T
        return sim(v-v.mean(1,keepdim=True))
    nodes=torch.arange(192,device='cuda')//8
    structure=(nodes[None]-nodes[:,None]==1).float()
    influence=torch.stack(effects).view(8,192,192).mean(0)
    assert influence.tril().count_nonzero()==0 and influence.sum()>0
    matrices=[structure,sim(centroids).abs(),corr(activ).relu(),corr(grad).relu(),influence,corr(risk).relu()]
    graph=[]
    for g in matrices:
        g.fill_diagonal_(0)
        val,dest=g.topk(8,dim=1)
        w=val/val.sum(1,keepdim=True).clamp_min(1e-9)
        graph.append(torch.zeros_like(g).scatter_(1,dest,w))
    t=torch.stack(graph)
    assert t.isfinite().all() and t.shape==(6,192,192)
    file=P/'graphs.npz'
    val,idx=t.topk(8,dim=2)
    np.savez_compressed(file,dst=idx.cpu().byte().numpy(),weight=val.cpu().numpy(),margin=torch.stack(delta).cpu().numpy(),
        influence=influence.cpu().numpy(),grad=torch.stack(grad).cpu().half().numpy(),risk=torch.stack(risk).cpu().half().numpy(),activation=torch.stack(activ).cpu().half().numpy())
    return dict(digest=sha(file),edges=t.count_nonzero(dim=(1,2)).tolist(),subjects=subjects,n=1536,peak=peak())
def collect_traces(start,stop):
    fit_check()
    data=allcases()
    with GPUModels(controller=False) as m:
        activate(m);w=weights(m);norms=layer_norms(m)
        for i in range(start,stop,20):
            dest=P/f'trace_{i}.npz'
            if dest.exists():continue
            raw=[];summary=[];meta=[]
            for j,c in enumerate(data[i:i+20],i):
                t,q=trace(m,c,w,j<20)
                raw.append(t);meta.append(q)
                if j>=480:summary.append(signals(m,c,norms)[0].cpu().half().numpy())
            tmp=dest.with_suffix('.partial')
            with tmp.open('wb') as f:
                np.savez_compressed(f,t=np.stack(raw),features=np.asarray(summary),meta=np.frombuffer(gzip.compress(json.dumps(meta,separators=(',',':')).encode(),mtime=0),dtype=np.uint8))
            tmp.replace(dest)
            print('traces',i+20,'of',stop,'peak',peak(),'bytes',dest.stat().st_size)
    return dict(peak=peak(),hashes=[sha(P/f'trace_{i}.npz') for i in range(start,stop,20)])
def capture5():return collect_traces(480,800)
def blind5():
    assert sha(P/'actions.gz')==read(P/'propose5.done')['actions']
    assert sha(P/'predictions.gz')==read(P/'propose5.done')['predictions']
    fit_check();cs=cases();data=[]
    with GPUModels(controller=False) as m:
        activate(m)
        for i in protocol()['blind_panel']:
            data.append(causal(m,cs[i],480+i))
            tick(len(data),40)
    put(P/'blind.gz',data)
    return dict(n=len(data)*12,commit=sha(P/'propose5.done'),peak=peak())


