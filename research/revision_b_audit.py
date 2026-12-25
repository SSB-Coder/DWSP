"""CPU only. Retrospective measurements based on archived, checked trial data."""
from revision_b_lock import *
import re,unicodedata as ud,collections as cc
import numpy as np

def norm(t):
    return ' '.join(ud.normalize('NFKC',t).casefold().split())
def fold(t):
    return ''.join(x for x in ud.normalize('NFKD',norm(t)) if x.isalnum())
def clean(t):
    return norm(t).strip(' .,!?:;"“”‘’()[]{}')
def degen(t):
    a=re.findall(r'\w+',norm(t))
    for w in range(1,5):
        if any(a[j:j+w]==a[j+w:j+2*w]==a[j+2*w:j+3*w] for j in range(len(a)-3*w+1)):return True
    return len(a)>=8 and max(cc.Counter(tuple(a[i:i+4]) for i in range(len(a)-3)).values())*2>=len(a)-3
def classify(t,aliases):
    return dict(exact=t.strip() in aliases,normalized=any(clean(t)==clean(q) for q in aliases),
                prefix=any(re.match(re.escape(norm(q))+r'(?!\w)',norm(t)) is not None for q in aliases),degenerate=degen(t))
def dataset():
    return {x['case_id']:x for x in json.loads(Path('data/counterfact.json').read_bytes())}
def aliases(d):
    names=cc.defaultdict(set);owner=cc.defaultdict(set)
    for x in d.values():
        a=x['requested_rewrite']
        for side in ['target_true','target_new']:
            v=a[side]
            if v.get('id') and clean(v['str']):
                names[v['id']].add(v['str'].strip());owner[clean(v['str'])].add(v['id'])
    return {i:sorted(s for s in arr if len(owner[clean(s)])==1) for i,arr in names.items()}
def leakage(d,spec):
    def fields(ids):
        sets=cc.defaultdict(set)
        for i in ids:
            a=d[i];r=a['requested_rewrite'];su=r['subject'];old,new=[norm(r[t]['str']) for t in ('target_true','target_new')]
            for key,val in [('subject',norm(su)),('alias_candidate',fold(su)),('relation',r['relation_id']),('answer_pair',(old,new))]:sets[key].add(val)
            vs=[r['prompt'].format(su)]+a['paraphrase_prompts'][:1]+a['neighborhood_prompts'][:2]
            hs=a['paraphrase_prompts'][1:]+a['neighborhood_prompts'][2:]
            for name,rows in [('visible',vs),('hidden',hs)]:
                for p in rows:
                    sets[name].add(norm(p));sets[name+'_pair'].add((norm(p),old,new))
        return sets
    parts={k:fields(spec[k]) for k in ('train','validation','cf')}
    out={}
    for x,y in [('train','validation'),('train','cf'),('validation','cf')]:
        a,b=parts[x],parts[y]
        pairs=[(k,k) for k in sorted(a)]+[('visible','hidden'),('hidden','visible'),('visible_pair','hidden_pair'),('hidden_pair','visible_pair')]
        out[x+'_'+y]={i+'_'+j:len(a[i]&b[j]) for i,j in pairs}
        out[x+'_'+y]['alias_examples']=sorted(a['alias_candidate']&b['alias_candidate'])
    vis={p.rstrip() for i in spec['cf'] for p in d[i]['neighborhood_prompts'][:2]}
    hid=[p.rstrip() for i in spec['cf'] for p in d[i]['neighborhood_prompts'][2:]]
    out['within_panel']=dict(slots=len(hid),distinct=len(set(hid)),shared_slots=sum(p in vis for p in hid),shared_strings=len(vis&set(hid)))
    return out
def curve(y,p):
    y=y.astype(int);pred=p>=.5
    order=np.argsort(-p,kind='stable');last=np.r_[p[order][1:]!=p[order][:-1],True]
    t=y[order].cumsum()[last];f=(1-y[order]).cumsum()[last];rec=t/max(1,t[-1]);fp=f/max(1,f[-1])
    prec=t/(t+f)
    ix=np.minimum((p*10).astype(int),9)
    cal=[[int(u.sum()),float(p[u].mean()),float(y[u].mean())] if (u:=ix==i).any() else [0,None,None] for i in range(10)]
    return dict(threshold=.5,tn_fp_fn_tp=np.bincount(2*y+pred,minlength=4).tolist(),brier=float(np.mean((p-y)**2)),
        auc=float(np.trapezoid(np.r_[0,rec],np.r_[0,fp])),ap=float(prec@np.diff(rec,prepend=0)),bins=cal,
        rocpr=np.c_[p[order][last],fp,rec,prec].round(8).tolist())
def run():
    pr=verify(True)
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    import milestone9_results as r
    r.setup()
    d=dataset();s=r.spec
    assert pr['cf']==s['cf'] and len(set(pr['generation'])-set(s['generation']))==300
    al=aliases(d)
    assert classify(' London.',['London'])['normalized'] and not classify('Londonderry',['London'])['prefix']
    assert degen('Sega '*12) and not degen('one two three four')
    R=dict(status='retrospective',lock=LOCK,leakage=leakage(d,s),groups={},exchange={},generation={},contrasts={})
    masks=np.array([q['before'][1]<=0 for q in r.cf])
    risk=np.array([sum(u>0 for u in q['before'][2:10]) for q in r.cf])
    R.update(eligible=int(masks.sum()),at_risk=np.bincount(risk,minlength=9).tolist())
    assert masks.sum()==720
    dose=[]
    for j,v in enumerate(r.read('../milestone8/dose8.done')['files']):
        path=f'../milestone8/dose_{5*j}.gz'
        assert sha256(OLD9/path)==v
        for row in r.read(path):
            assert row['id']==s['train'][row['index']]
            events=[r.event(row['before'],t['margins'])[:3] for t in row['trials']]
            assert all(tuple(e)==(t['strict'],t['harm'],t['lost']) for e,t in zip(events,row['trials']))
            dose.append(events)
    y=np.array(dose);assert y.shape==(160,3,3)
    R['training_oracle']=dict(n=len(y),strict_by_strength=y[:,:,0].sum(0).tolist(),harm_by_strength=y[:,:,1].sum(0).tolist(),
        any_strict=int(y[:,:,0].max(1).sum()),any_no_harm=int((y[:,:,1].min(1)==0).sum()),all_harm=int(y[:,:,1].min(1).sum()))
    for arm in 'AEFG':
        for tag in r.tags(arm):
            raw=r.values(tag,'forced');sel=r.values(tag)
            obs=[q['events'][tag]['change'][0] for q in r.cf]
            acts=[q['arms'][tag] for q in r.ds[:800]]
            p=np.stack([x['forecast'] for x in acts]); ix=np.argsort([x['rank'] for x in acts])
            cnt=raw[ix,:4].cumsum(0).astype(int)
            frontier=np.vstack([np.zeros((1,4)),cnt])[np.searchsorted(cnt[:,2],range(101),side='right')].astype(int)
            mag=np.array([[x['layer'],x['delta_l2'],x['entries_changed'],x['inputs']] for x in obs])
            R['groups'][tag]=dict(uniform_per100=(raw[:,1:4].mean(0)*100).tolist(),selected_per100=(sel[:,1:4].sum(0)/4).tolist(),
                    eligible_forced_per100=(raw[masks,1:4].mean(0)*100).tolist(),eligible_selected_n=int(sel[masks,0].sum()),
                    harm_at_risk=[int(raw[:,3].sum()),int(risk.sum())],prefix=cnt.tolist(),harm_budget=frontier.tolist(),
                    strict=curve(raw[:,1],p[:,4]),harm=curve(raw[:,2],p[:,2]),weights=np.c_[mag,raw[:,1:4]].round(7).tolist(),
                    correlations=np.corrcoef(np.c_[mag,raw[:,1:4]].T).tolist())
        for ed in 'AEFG':
            R['exchange'][arm+ed]=[(r.values(ed+str(i),'forced')[:,1:4].T@r.values(arm+str(i))[:,0]).tolist() for i in s['seeds']]
    for mode in ['forced','selected']:
        z=np.array([(r.values('F'+str(i),mode)[:,1]-r.values('G'+str(i),mode)[:,1])*(100 if mode=='forced' else 200) for i in s['seeds']])
        R['contrasts'][mode]=dict(seed=z.mean(1).tolist(),loo=[float(np.delete(z,i,0).mean()) for i in range(3)],paired=r.paired(z.mean(0),1).tolist())
    for k in ['base','A','E','F','G']:
        rows=[]
        for u in r.gen[:100]:
            rq=d[u['id']]['requested_rewrite']; t=u['before'] if k=='base' else u['events'][r.tag1(k)]['text']
            a=[classify(v,[rq[key]['str'].strip()]+al.get(rq[key]['id'],[])) for v,key in zip(t,['target_new']*2+['target_true']*2,strict=True)]
            rows.append(a)
        R['generation'][k]={key:[sum(l[j][key] for l in rows) for j in range(4)] for key in a[0]}
    fs={k:emit(k,v) for k,v in [('aliases.gz',al),('audit.gz',R)]}
    receipt('audit',fs)
    for k in ['leakage','training_oracle','contrasts','generation']:print(k,R[k])
if __name__=='__main__':run()
