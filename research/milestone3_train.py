"""Train-only repeated interventions. Edit actions are never selected against hidden test answers."""
from milestone3 import *
def swapped(c):
    d=deepcopy(c)
    d['old'],d['new']=c['new'],c['old']
    for g in ('rewrite','seen_paraphrase','blind_paraphrases'):
        d['groups'][g]=[(tag,p,b,a) for tag,p,a,b in c['groups'][g]]
    return d
def proposal(j,p,up=False,fine=0.):
    return dict(layers=[int(j)],params=[list(map(float,p))],up=bool(up),fine=float(fine))
def row_for(m,c,ev,test,before,a):
    parts=materialize(m,c,ev,a)
    with patch(m,parts) as delta:after=test()
    q=dict(**outcome(before,after),margins=after,norm=delta[0]['relative_l2'])
    return dict(**q,action=a,reward=gain(q),delta=delta[0])
def explore(m,c,ev,seed):
    rng=random.Random(seed)
    test=compiled(m,cfrows(c,False))
    before=test()
    trials=[]
    for k,l in enumerate([0,rng.randint(1,3),rng.randint(4,12),rng.randint(13,23),rng.randint(0,7)]):
        # Random structure held constant across a four-point dose response.
        param=np.random.default_rng(seed*7+k).normal(0,.83,12).clip(-2,2)
        fraction=[0.,.46,.68][rng.randrange(3)]
        for level in (-2.0,-.7,.45,1.8):
            param[10]=level
            trials.append(row_for(m,c,ev,test,before,proposal(l,param,k==4,fraction)))
    assert before==test() and len(trials)==20
    return dict(id=c['case_id'],before=before,trials=trials)
def collect3():
    fit_check()
    spec=protocol()
    ids=spec['train_panel']
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        paired=0;successful=0;bad=0
        for offset in range(0,100,5):
            dest=P/f'pair_{offset}.gz'
            if not dest.exists():
                group=[]
                for idx in ids[offset:offset+5]:
                    c=dev('train',idx)
                    ev=signals(m,c,norms)
                    row=explore(m,c,ev,SEED+idx)
                    group.append(dict(index=idx,**row))
                put(dest,group)
            for row in get(dest):
                assert row['id']==spec['train'][row['index']]
                t=row['trials']
                good=sum(v['strict'] for v in t)
                successful+=good;bad+=sum(v['harm'] for v in t)
                paired+=int(0<good<len(t))
            print('paired training',offset+5,'of 100','positive trials',successful,'diverse cases',paired,'peak',peak())
        # Clean examples reuse the true target, restricted to already-correct source and hidden answers.
        path=P/'clean.gz'
        if not path.exists():
            clean=[]
            for kind,limit in [('train',20),('val',12)]:
                n=0
                for i in range(400 if kind=='train' else 80):
                    c=swapped(dev(kind,i))
                    trial=compiled(m,cfrows(c,False));a=trial()
                    if min(a[:2])<=0:continue
                    ev=signals(m,c,norms)
                    obs=row_for(m,c,ev,trial,a,proposal(0,[.1]*12))
                    assert trial()==a
                    clean.append(dict(index=i,kind=kind,id=c['case_id'],feat=ev[0].cpu().tolist(),before=a,trial=obs))
                    n+=1
                    if n==limit:break
                assert n==limit
            put(path,clean)
    return dict(paired=paired,strict=successful,harm=bad,total=2000,clean=32,peak=peak())

