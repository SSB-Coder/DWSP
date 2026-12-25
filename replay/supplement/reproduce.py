"""CPU-only, model-free replay. Usage: python3 -B reproduce.py [--create on initial construction only]."""
import io,csv,hashlib,sys
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
assertions=__debug__
if not assertions:raise RuntimeError('Do not use -O')
create=sys.argv[1:]==['--create']
def digest(x):return hashlib.sha256(x).hexdigest()
def check(path,buf):
    q=D/path
    if create and not q.exists():
        tmp=q.with_suffix(q.suffix+'.partial');tmp.write_bytes(buf);tmp.replace(q)
    assert q.read_bytes()==buf,path
def tab(name,rows):
    path='tables/'+name+'.csv'
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader()
    for r in rows:w.writerow({k:round(float(v),9) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    buf=f.getvalue().encode()
    check(path,buf)
    check('checkpoints/03-'+name+'.sha256',(digest(buf)+'  '+path+'\n').encode())
for f in (D/'checkpoints').glob('0[012]*.sha256'):
    for line in f.read_text().splitlines():
        h,p=line.split('  ');assert digest((D/p).read_bytes())==h
def boot(d,rel,draw_seeds=True):
    # Resample relation clusters and their cases, matched across all sampled seed pairs.
    rng=np.random.default_rng(931001)
    groups=[np.flatnonzero(rel==r) for r in np.unique(rel)]
    n=len(groups)
    out=[]
    for _ in range(100):
        seeds=rng.integers(d.shape[0],size=(200,d.shape[0])) if draw_seeds else None
        c=rng.integers(n,size=(200,n))
        m=d[seeds].mean(1) if draw_seeds else np.broadcast_to(d.mean(0),(200,len(rel)))
        num=np.zeros(200);den=np.zeros(200)
        for j,idx in enumerate(groups):
            draw=np.where(c==j)[0]
            x=rng.choice(idx,size=(len(draw),len(idx)))
            np.add.at(num,draw,m[draw[:,None],x].sum(1))
            np.add.at(den,draw,len(idx))
        out.extend(num/den)
    assert len(out)==20000
    return np.quantile(out,[.025,.975])
def events(a,b):
    lost=(a[...,2:10]&~b[...,2:10]).any(-1)
    return b[...,0]&~a[...,1]&b[...,1]&~lost,lost
p=np.load(D/'panel.npz',allow_pickle=False)
seeds=p['seeds'];rel=p['rel'];a=p['before']
assert len(set(rel))==33 and len(set(p['ids']))==800
assert list(seeds)==[3101,3107,3111,3119,3121]
Y={};Z={};rates=[];bs=[];bsave=[]
for k in ['F','G','P','H','I','J2']:
    b=p[k] if k!='J2' else p[k][None]
    y,h=events(a,b);Y[k]=y.astype(float);Z[k]=h
    risk=np.broadcast_to(a[:,2:10],b[...,2:10].shape)
    lost=risk&~b[...,2:10]
    rates.append(dict(arm=k,n=y.size,source=b[...,0].sum(),flip=(~a[:,1]&b[...,1]).sum(),
               strict=y.sum(),harm=h.sum(),at_risk=risk.sum(),lost=lost.sum(),retained=(risk&~lost).sum(),
               primed_pre_pct=100*a[:,10:].mean(),primed_after_pct=100*b[...,10:].mean()))
    if k=='J2':continue
    v=p[k+'val']
    ys=events(v[:,:,0],v[:,:,1])
    for j,(label,z) in enumerate([('success',y),('harm',h)]):
        pred=p[k+'pred'][:,j]
        assert pred.shape==z.shape==(5,800)
        val=ys[j].mean(1)
        rate=z.mean(1)
        model=((pred-z)**2).mean(1)
        emp=rate*(1-rate)
        vc=((val[:,None]-z)**2).mean(1)
        for i,s in enumerate(seeds):
            bs.append(dict(arm=k,target=label,seed=s,test_rate=rate[i],validation_rate=val[i],brier=model[i],constant_test=emp[i],constant_validation=vc[i]))
        bsave.append(dict(arm=k,target=label,brier=model.mean(),constant_test=emp.mean(),constant_validation=vc.mean(),
                     skill_test=1-model.mean()/emp.mean(),skill_validation=1-model.mean()/vc.mean()))
tab('efficacy',rates);tab('brier_seeds',bs);tab('brier',bsave)
assert Y['F'].sum()==726 and Y['G'].sum()==652
c=p['clash'];ix=p['comparison']
assert len(set(ix))==200 and (~c.any(1)).sum()==447 and (~a[:,1]).sum()==720
contrasts=[]
def compare(label,k,idx):
    f,g=Y['F'][:,idx],Y[k][:,idx]
    r=rel[idx]
    delta=(f-g)*100
    lo,hi=boot(delta,r)
    contrasts.append(dict(sample=label,arm=k,subjects=len(r),relations=len(set(r)),F_success=100*f.mean(),other_success=100*g.mean(),
                     gap=delta.mean(),lo=lo,hi=hi,F_harm=100*Z['F'][:,idx].mean(),other_harm=100*Z[k][:,idx].mean()))
    print(label,k,delta.mean(),lo,hi)
for k in ['G','P','H','I','J2']:compare('full',k,np.arange(800))
np.testing.assert_allclose([contrasts[0]['lo'],contrasts[0]['hi']],[-1.167357200421242,5.01650716911156],rtol=0,atol=1e-12)
compare('screened','G',~c.any(1));compare('eligible','G',~a[:,1]);compare('unscaled200','G',ix)
tab('contrasts',contrasts)
tab('overlap',[dict(hidden=u,answer_pair=v,n=((c[:,0]==u)&(c[:,1]==v)).sum()) for u in (0,1) for v in (0,1)])
gaps=100*(Y['F']-Y['G']).mean(1)
rank=p['Frank']
assert np.all(np.sort(rank,axis=1)==np.arange(1,801))
selected=(rank<=400)
gain=100*(Y['F']*(2*selected-1)).mean(1)
tab('seeds',[dict(seed=s,gap=gaps[i],F_selected_minus_forced=gain[i]) for i,s in enumerate(seeds)])
half=2.7764451051977987*gaps.std(ddof=1)/np.sqrt(5)
f,g=p['F2101'],p['G2101']
assert f.sum(1).tolist()==[131,165] and g.sum(1).tolist()==[140,135]
old,new=100*(f-g).astype(float)
swing=(new-old)[None]
lo,hi=boot(swing,rel,False)
prior=p['oldgap']
assert prior[0]==old.mean()
tab('sensitivity',[dict(seed_t_lo=gaps.mean()-half,seed_t_hi=gaps.mean()+half,old2101=old.mean(),new2101=new.mean(),swing=swing.mean(),
                  swing_lo=lo,swing_hi=hi,two_fit_SD=np.std([old.mean(),new.mean()],ddof=1),
                  old3=prior.mean(),substitute3=prior.mean()+swing.mean()/3,old8=np.r_[prior,gaps].mean(),
                  substitute8=np.r_[prior,gaps].mean()+swing.mean()/8)])
files=[np.load(D/f'text_{x}.npz',allow_pickle=False) for x in (0,100,200)]
ids=np.concatenate([v['index'] for v in files]);tags=files[0]['tags']
assert len(set(ids))==300 and all((v['tags']==tags).all() for v in files)
bits=np.concatenate([v['bits'] for v in files])
assert bits.shape==(300,7,10,5)
want,foil,rep,whole,prefix=bits.transpose(3,0,1,2)
assert not whole.any() and prefix[:,0,2:].sum()==334
stop=want&~foil&~rep
text=[];percase=[]
for j,tag in enumerate(tags):
    good=stop[:,j];before=stop[:,0]
    lost=(before[:,2:]&~good[:,2:]).sum(1)
    pair=good[:,:2].all(1)
    newpair=pair&~before[:,:2].all(1)
    event=newpair&(lost==0)
    si=list(seeds).index(int(tag[1:])) if j else None
    strict=Y[tag[0]][si,ids].astype(bool) if j else np.zeros(300,bool)
    for t,i in enumerate(ids):
        percase.append(dict(index=i,tag=tag,source=int(good[t,0]),paraphrase=int(good[t,1]),pair=int(pair[t]),newpair=int(newpair[t]),
                        neighbor_hits=good[t,2:].sum(),at_risk=before[t,2:].sum(),lost=lost[t],behavior=int(event[t]),strict=int(strict[t]),joint=int(event[t]&strict[t])))
    text.append(dict(tag=tag,n=300,source=good[:,0].sum(),paraphrase=good[:,1].sum(),pair=pair.sum(),newpair=newpair.sum(),strict=strict.sum(),
                behavior=event.sum(),joint=(event&strict).sum(),neighbor_hits=good[:,2:].sum(),at_risk=before[:,2:].sum(),lost=lost.sum(),harm=(lost>0).sum(),
                ambiguous=(want[:,j]&foil[:,j]).sum(),repetitive_hits=(want[:,j]&~foil[:,j]&rep[:,j]).sum()))
for arm in 'FG':
    text.append({k:arm if k=='tag' else sum(x[k] for x in text if x['tag'].startswith(arm) and len(x['tag'])>1) for k in text[0]})
tab('stop',text);tab('stop_cases',percase)
print('PASS. Frozen full answer floor intact. Replayed eight paired intervals and two fixed-fit sensitivity checks.')
