"""Read-only captures, compact intermediate decoding and controlled causal interventions."""
from milestone4 import *
def prompt(m,c):
    _,s,a,b=c['groups']['rewrite'][0]
    q=encode_prompt(m._tokenizer,s,c['subject'])
    targets=[m._tokenizer.encode(t,add_special_tokens=False)[0] for t in [a,b]]
    return q['input'],q['subject'],targets
def block(m):return m._model.model.language_model
@torch.no_grad()
def weights(m):
    return torch.stack([m.matrix(j).norm(dim=0,dtype=torch.float32) for j in range(24)])
@torch.no_grad()
def trace(m,c,w,details=False):
    # Generate exactly four steps unless EOS. Then replay those tokens without cache.
    ids,pos,targets=prompt(m,c)
    seq=m._model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=4,use_cache=True,do_sample=False,pad_token_id=m._tokenizer.pad_token_id)
    generated=seq[0,ids.size(1):].tolist()
    select=[pos,ids.size(1)-1]+list(range(ids.size(1),seq.size(1)))
    while len(select)<6:select.append(select[-1])
    indices=torch.tensor(select,device='cuda')
    ins=[];outs=[];mlp=[];keys=[];heads=[]
    def output(mod,args,o):
        ins.append(args[0][0,indices].float());outs.append(o[0,indices].float())
    def hidden(mod,args,o):
        keys.append(args[0][0,indices].float());mlp.append(o[0,indices].float())
    def headout(mod,args):
        heads.append(args[0][0,indices].float().reshape(6,8,256).norm(dim=-1))
    with ExitStack() as stack:
        for layer in m.layers():
            stack.callback(layer.register_forward_hook(output).remove)
            stack.callback(layer.mlp.down_proj.register_forward_hook(hidden).remove)
            if layer.block_type=='full_attention':
                stack.callback(layer.self_attn.o_proj.register_forward_pre_hook(headout).remove)
        y=block(m)(input_ids=seq,use_cache=False).last_hidden_state
    h0,h1,x,ymlp=[torch.stack(t) for t in (ins,outs,keys,mlp)]
    mix=h1-h0-ymlp
    normed=block(m).norm(h1.to(y.dtype))
    ref=y[0,indices]
    norm_err=float((normed[-1].float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-7))
    assert norm_err<.005,norm_err
    normed[-1].copy_(ref)
    # Read target-vs-old logits, using the same normalization as the final language head.
    head=m._model.lm_head
    lens=F.linear(normed,head.weight[targets]).float()
    last=head(y[0,ids.size(1)-1:ids.size(1)]).float()[0]
    actual=last[targets]
    parity=float((lens[-1,1]-actual).abs().max())
    assert parity<.6
    def lognorm(a):return a.norm(dim=-1).clamp_min(1.e-6).log()
    def cos(a,b):return F.cosine_similarity(a,b,dim=-1)*6
    def groups(a):return lognorm(a.reshape(24,6,8,-1))
    contrib=x.abs()*w[:,None]
    top,idx=contrib.max(-1)
    # Six time/position slots with 32 signals each. Column norms are measured on the real down matrices.
    lens_diff=lens[...,0]-lens[...,1]
    extra=torch.stack([lognorm(h0),lognorm(h1),lognorm(ymlp),cos(h0,h1),
        lognorm(mix),cos(mix,h0),cos(mix,ymlp),cos(mix,mix[:,:1]),
        lens[...,0]/2,lens[...,1]/2,lens_diff/2,torch.diff(lens_diff,dim=0,prepend=torch.zeros_like(lens_diff[:1]))/2,
        top.clamp_min(1e-6).log(),idx.float()/512-6,top/contrib.norm(dim=-1).clamp_min(1e-6)*10,cos(x,x[:,:1])],-1)
    raw=torch.cat([groups(x),extra,groups(contrib)],-1)
    assert raw.shape==(24,6,32) and raw.isfinite().all()
    # One scale per trace channel. The partial head uses fixed-scale quantization so no future values set its scale.
    scales=torch.tensor([16.]*12+[16.,6.,6.,6.]+[28.]*4+[16.,6.,10.,6.]+[16.]*8,device='cuda')/127
    encoded=(raw/scales).round().clamp(-127,127).to(torch.int8)
    restored=encoded.float()*scales
    rel=float((restored-raw).norm()/raw.norm())
    entropy=-(last.log_softmax(-1)*last.softmax(-1)).sum()
    audit=dict(id=c['case_id'],tokens=generated,pos=select,targets=targets,actual=actual.tolist(),lens=lens_diff[:,1].tolist(),
        heads=torch.stack(heads)[:,1].half().tolist(),top=idx[:,1].tolist(),entropy=float(entropy),relative=rel,norm_err=norm_err,parity=parity,greedy_match=generated[0]==int(last.argmax()))
    if details:
        audit.update(preview=m._tokenizer.decode(generated),mix=lognorm(mix)[:,1].tolist(),mlp=lognorm(ymlp)[:,1].tolist())
    return encoded.cpu().numpy(),audit
def sites(i):
    rng=random.Random(SEED+900+i)
    return [rng.randrange(a,a+6) for a in (0,6,12,18)]
@torch.no_grad()
def causal(m,c,i):
    # Same length, simultaneous independent rows. Restore subject state on the corrupted row only.
    ids,pos,targets=prompt(m,c)
    raw=block(m).embed_tokens(ids)
    rows=raw.expand(14,-1,-1).clone()
    rows[1,pos]=0
    rows[10:,pos]=0
    group=[]
    def suppress(k):
        def hook(mod,args):
            x=args[0].clone()
            # Zero the most energetic 1/8 of MLP inputs on the prediction token.
            j=int(x[0,-1].float().reshape(8,-1).norm(dim=1).argmax())
            group.append(j)
            x[2+k,-1,j*768:(j+1)*768]=0
            return (x,)
        return hook
    def mixer(k):
        def hook(mod,args,out):
            x=(out[0] if isinstance(out,tuple) else out).clone()
            x[6+k,-1]=0
            return (x,*out[1:]) if isinstance(out,tuple) else x
        return hook
    def patch_subject(k):
        def hook(mod,args,out):
            x=out.clone()
            x[10+k,pos]=out[0,pos]
            return x
        return hook
    with ExitStack() as stack:
        for k,j in enumerate(sites(i)):
            l=m.layers()[j]
            stack.callback(l.mlp.down_proj.register_forward_pre_hook(suppress(k)).remove)
            stack.callback((l.self_attn if l.block_type=='full_attention' else l.linear_attn).register_forward_hook(mixer(k)).remove)
            stack.callback(l.register_forward_hook(patch_subject(k)).remove)
        h=block(m)(inputs_embeds=rows,use_cache=False).last_hidden_state
    scores=F.linear(h[:,-1],m._model.lm_head.weight[targets]).float()
    margins=scores[:,0]-scores[:,1]
    delta=(margins[2:]-torch.cat([margins[0].expand(8),margins[1].expand(4)])).view(3,4).T
    assert delta.isfinite().all() and len(group)==4
    return dict(index=i,id=c['case_id'],sites=sites(i),group=group,before=margins[:2].tolist(),delta=delta.tolist())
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
        if start==0:
            check=[causal(m,c,j) for j,c in enumerate(data[:3])]
            # Verify individual hook cleanup, identical repeated measurements and finite compression.
            assert check[0]==causal(m,data[0],0)
            z=np.load(P/'trace_0.npz')
            meta=json.loads(gzip.decompress(z['meta'].tobytes()))
            return dict(peak=peak(),pilot=check,relative=mean(q['relative'] for q in meta),parity=max(q['parity'] for q in meta),
                greedy=sum(q['greedy_match'] for q in meta),projected=(P/'trace_0.npz').stat().st_size*42)
    return dict(peak=peak(),hashes=[sha(P/f'trace_{i}.npz') for i in range(0,stop,20)])
def pilot4():return collect_traces(0,20)
def capture4():return collect_traces(20,840)


@torch.no_grad()
def trajectory(m,c):
    ids,pos,target=prompt(m,c)
    obs=[]
    def tap(mod,args,o):obs.append(o[0,-1].detach())
    with ExitStack() as stack:
        for j in (5,11,17,23):stack.callback(m.layers()[j].register_forward_hook(tap).remove)
        block(m)(input_ids=ids,use_cache=False)
    z=F.linear(block(m).norm(torch.stack(obs)),m._model.lm_head.weight[target]).float()
    return (z[:,0]-z[:,1]).tolist()
def interventions4():
    fit_check()
    spec=protocol();rows=[]
    with GPUModels(controller=False) as m:
        activate(m)
        for i in spec['train_panel']:
            rows.append(causal(m,dev('train',i),i))
            tick(len(rows),100)
    put(P/'causal.gz',rows)
    return dict(n=12*len(rows),digest=sha(P/'causal.gz'),peak=peak())
def linked4():
    fit_check()
    spec=protocol()
    clean=allcases()[800:]
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for off in range(0,100,5):
            path=P/f'linked_{off}.gz'
            if path.exists():continue
            batch=[]
            for i in spec['train_panel'][off:off+5]:
                c=dev('train',i)
                signal=signals(m,c,norms)
                trial=compiled(m,cfrows(c,False));a=trial();init=trajectory(m,c)
                rng=random.Random(SEED+i)
                events=[]
                for n,j in enumerate([0,rng.randint(1,4),rng.randint(5,12),rng.randint(13,23),rng.randint(0,8)]):
                    vals=np.random.default_rng(SEED+37*i+n).normal(0,.87,12).clip(-2,2)
                    frac=rng.choice([0.,.4,.6,.82])
                    for dose in [rng.uniform(-2,-.25),rng.uniform(.1,2)]:
                        vals[10]=dose
                        act=proposal(j,vals,n==4,frac)
                        with patch(m,materialize(m,c,signal,act)) as d:
                            after=trial()
                            post=trajectory(m,c)
                        events.append(dict(action=act,delta=d[0],margins=after,post=post,**outcome(a,after)))
                assert trial()==a and trajectory(m,c)==init
                batch.append(dict(index=i,id=c['case_id'],before=a,initial=init,trials=events))
            put(path,batch)
            print('trace-linked training edits',(off+5)*10,'of 1000',peak())
        controls=[]
        for k,c in enumerate(clean):
            trial=compiled(m,cfrows(c,False));a=trial()
            assert min(a[:2])>0,(c['case_id'],a[:2])
            t=row_for(m,c,signals(m,c,norms),trial,a,proposal(0,[.1]*12))
            controls.append(dict(id=c['case_id'],index=800+k,before=a,trial=t))
        put(P/'clean.gz',controls)
    return dict(n=1000,clean=len(controls),peak=peak())
def blind4():
    assert sha(P/'actions.gz')==read(P/'propose4.done')['actions']
    assert sha(P/'predictions.gz')==read(P/'propose4.done')['predictions']
    fit_check();cs=cases();data=[]
    with GPUModels(controller=False) as m:
        activate(m)
        for i in protocol()['blind_panel']:
            data.append(causal(m,cs[i],480+i))
            tick(len(data),40)
    put(P/'blind.gz',data)
    return dict(n=len(data)*12,commit=sha(P/'propose4.done'),peak=peak())

