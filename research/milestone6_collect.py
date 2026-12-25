"""Milestone 6. Real train-only interventions, sparse group executor and direct basis."""
from milestone6 import *
def action6(m,c,ev,a):
    mode=a.get('mode','base')
    if mode=='base':return materialize(m,c,ev,a)
    j=a['layers'][0]
    p=torch.tensor(a['params'][0],device='cuda',dtype=torch.float32)
    feat,t,h,ref,norm=ev
    assert not a['up']
    if mode=='direct':
        # No gradient in either generated factor. d1 chooses coefficients over the
        # request activations and target/foil output embeddings.
        _,_,target=prompt(m,c)
        b=unit(m._model.lm_head.weight[target].float())
        key=unit((1-p[8].sigmoid())*t[j,0]+p[8].sigmoid()*t[j,2])
        key=unit(key*p[:8].tanh().repeat_interleave(768))
        v=unit((1+p[9].tanh())*b[0]-(1+p[11].tanh())*b[1])
        s=float(norm[j]*(.009+.045*torch.sigmoid(1.3*p[10])))
        e=dict(layer=j,key=key,vector=v)
    else:
        assert mode=='sparse'
        # The learned fine density selects 4..16 blocks from 32. Rank and amplitude
        # use d1 scores at the parent and child level. Orthogonalize only on support.
        r=torch.tensor(a['groups'],device='cuda')
        n=max(4,min(16,round(a['fine']*16)))
        mask=torch.zeros_like(r)
        keep=r.topk(n).indices
        mask[keep]=.25+1.5*r[keep].sigmoid()
        mask=mask.repeat_interleave(192)
        pos=.05+.9*torch.sigmoid(1.5*p[8])
        mix=.15+.7*torch.sigmoid(p[11])
        comb=torch.stack([(1-pos)*mix,(1-pos)*(1-mix),pos*mix,pos*(1-mix)])
        u=comb@h[j]
        v=comb@t[j]*mask
        z=ref[j]*mask
        key=unit(v-z.T@torch.linalg.solve(z@z.T+.025*torch.eye(2,device='cuda'),z@v))
        direction=unit(u.sign()*u.abs().clamp_min(1e-12).pow(.12+.76*p[9].sigmoid()))
        if float(direction.norm())<.99:direction=unit(h[j,0])
        e=dict(layer=j,key=key,vector=direction)
        s=float(norm[j]*(.009+.045*torch.sigmoid(1.3*p[10])))
    assert e['key'].norm()>.99 and e['vector'].norm()>.99
    return [(e,s)]
def trial6(m,c,ev,test,before,a):
    with patch(m,action6(m,c,ev,a)) as delta:after=test()
    return dict(**outcome(before,after),action=a,margins=after,delta=delta[0])
def develop6():
    fit_check()
    spec=protocol()
    cs=allcases()
    pool=cs[:480]+cs[1130:]
    assert len(pool)==520
    rng=random.Random(SEED+23)
    panel=set(rng.sample(range(400),128))
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for off in range(0,520,20):
            path=P/f'dev_{off}.npz'
            if path.exists():continue
            rows=[];fine=[]
            for i in range(off,off+20):
                c=pool[i];ev=signals(m,c,norms)
                fine.append(fine6(ev))
                if i not in panel:continue
                assert c['case_id']==spec['train'][i]
                test=compiled(m,cfrows(c,False));a=test();trials=[]
                gen=np.random.default_rng(SEED+i)
                for j in [int(gen.integers(0,6)),int(gen.integers(6,24))]:
                    scores=gen.normal(0,1,32).clip(-2,2)
                    x=gen.normal(0,.65,12).clip(-2,2)
                    for mode in ('sparse','direct'):
                        for sign,level in [(1,-1.),(1,1.),(-1,1.)]:
                            u=x.copy();u[10]=level
                            if mode=='direct':u[:8]=sign*(.8+.3*x[:8])
                            else:u[:8]=scores.reshape(8,4).mean(1)*sign
                            b=dict(**proposal(j,u,False,.625 if mode=='sparse' else 1.),mode=mode)
                            if mode=='sparse':b['groups']=(scores*sign).tolist()
                            trials.append(trial6(m,c,ev,test,a,b))
                assert a==test()
                rows.append(dict(index=i,id=c['case_id'],before=a,trials=trials))
            tmp=path.with_suffix('.partial')
            with tmp.open('wb') as f:np.savez_compressed(f,fine=np.stack(fine),rows=np.frombuffer(gzip.compress(json.dumps(rows,separators=(',',':'),allow_nan=False).encode(),mtime=0),dtype=np.uint8))
            tmp.replace(path)
            print('development',off+20,'of 520',peak())
    return dict(files=[sha(P/f'dev_{i}.npz') for i in range(0,520,20)],panel=sorted(panel),peak=peak())
