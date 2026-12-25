"""Offline reconstruction and verification of Milestone 6, without model execution."""
import base64,gzip,hashlib,html,io,json,sys,math
from functools import lru_cache
from pathlib import Path
from statistics import mean
from collections import Counter
import numpy as np
from milestone2_results import check,sha,auroc,mdtable,starts,as_pct,interval
ROOT=Path(__file__).resolve().parent
P=ROOT/'runs/milestone6'
oldsha='ea24526f6aa90b3498c683c71e880095f295f0a9f545830ff26a901a04c43c9f'
spec=json.loads((P/'protocol.json').read_text())
names=spec['versions']
seeds=spec['seeds']
titles={58:'How much of d1 learned?',59:'What changed with query-specific graphs?',60:'What happened in controlled training edits?',61:'Can d1 predict the outcome?',62:'Which weights did each controller change?',63:'Did feedback help on fresh requests?',64:'Fourteen versions at equal coverage',65:'Do edits transfer and preserve other skills?'}
captions={58:'Eight training epochs and the trainable head parameters',59:'Comparing graph controls on the same 50 subjects',60:'Direction, location and magnitude on training subjects',61:'Ranking success and damage before an edit',62:'Layer choices and changed entries by version',63:'Matched before and after feedback comparisons',64:'CounterFact strict success and damage per 100 selected edits',65:'Generated answers and general capability changes'}
def read(name):
    path=P/name
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes())
def tags(k):
    return [k+str(s) for s in (seeds[:1] if k=='C' else seeds)]
def tag1(k):return tags(k)[0]
def name(k):return k+' · '+names[k]
def event(a,b):
    lost=sum(x>0 and y<=0 for x,y in zip(a[2:10],b[2:10],strict=True))
    return [int(a[1]<=0 and b[0]>0 and b[1]>0 and lost==0),int(lost>0),lost,int(b[0]>0),int(b[1]>0),sum(x>0 for x in b[2:10])/8,mean([x>0 for x in b[10:]]) if len(b)>10 else 0.]
def zmetric(a,b):
    lost=sum(x and not y for x,y in zip(a[2],b[2],strict=True))
    return [int(not all(a[1]) and all(b[0]) and all(b[1]) and lost==0),int(lost>0),lost,*map(mean,b),int(b[1][0])]

alltags=sum([tags(k) for k in names],[])
def dataset():
    def data(path):return json.loads((ROOT/'data'/path).read_text())
    cf={r['case_id']:r['requested_rewrite'] for r in data('counterfact.json')}
    zs=data('zsre_mend_eval.json')
    mq={r['case_id']:r['requested_rewrite'][0] for r in read('../../data/mquake_v2.json.gz')['cases']}
    def info(i,r):return dict(id=i,subject=r['subject'],old=r['target_true']['str'],new=r['target_new']['str'])
    return [info(i,cf[i]) for i in spec['cf']]+[dict(id=i,subject=zs[i]['subject'],old=old,new=zs[i]['answers'][0].strip()) for i,old in spec['zs']]+[info(i,mq[i]) for i in spec['mq']]

def batches(pattern,hashes):
    rows=[]
    for i,h in enumerate(hashes):
        path=pattern.format(i*5)
        check(sha(P/path)==h,'Changed evidence '+path)
        a=read(path)
        check(len(a)==5,'Block length')
        rows.extend(a)
    return rows

def check_training():
    global meta,dev,audit
    check(sha(P/'protocol.json')==read('register.done')['sha'],'Registration')
    for f,h in spec['hashes'].items():check(sha(ROOT/'data'/f)==h,'Dataset '+f)
    check(read('../../data/mquake_v2.json.gz')['sha']==spec['mqhash'],'Multi-hop source')
    check(len(set(spec['train']+spec['validation']+spec['cf']))==880,'CounterFact splits')
    check(sha(P/'requests.safetensors')==read('requests6.done')['hash'],'d1 requests')
    meta=[];dev=[]
    for key in ('capture6','develop6'):
        record=read(key+'.done')
        for j,digest in enumerate(record.get('files',record.get('hashes'))):
            p=P/(f'trace_{480+j*20}.npz' if key=='capture6' else f'dev_{j*20}.npz')
            check(sha(p)==digest,'Changed block '+str(p))
            with np.load(p) as z:
                check(z['fine'].shape[1:]==(24,32,4),'Channel traces')
                if key=='capture6':meta.extend(json.loads(gzip.decompress(z['meta'].tobytes())))
                else:dev.extend(json.loads(gzip.decompress(z['rows'].tobytes())))
    check([r['index'] for r in dev]==record['panel'] and len(dev)==128,'Development')
    for r in dev:
        check(r['id']==spec['train'][r['index']] and len(r['trials'])==12,'Training-only edits')
        for t in r['trials']:verify_trial(r,t)
    check([r['id'] for r in meta]==[r['id'] for r in ds],'Trace keys')
    audit=read('audit6.done')['rows']
    check([r['id'] for r in audit]==[i for i,_ in spec['zs'][:20]],'zsRE audit')
def verify_trial(row,t):
    check(event(row['before'],t['margins'])[:3]==[t['strict'],t['harm'],t['lost']],'Training outcome mismatch')
    check(t['delta']['entries_changed']>0,'Empty edit')

@lru_cache(None)
def setup():
    global ds,cf,zs,gen,lock,log,mmlu,blind,forecasts,fits,rewards,controls
    ds=dataset()
    norm=lambda d:' '.join(d['subject'].casefold().split())
    subjects=set(map(norm,ds))
    check(len(subjects)==650,'Duplicate subjects')
    for phase in (3,4,5):
        check(subjects.isdisjoint(map(norm,read('../milestone%d/actions.gz'%phase)[:320])),'Earlier subjects')
    for phase in (1,2,3,4,5):
        check(set(spec['mmlu']).isdisjoint(read('../milestone%d/protocol.json'%phase)['mmlu']),'MMLU-Pro overlap')
    check_training()
    lock=read('freeze6.done')
    run=read('evaluate6.done')
    check(sha(P/'protocol.json')==lock['protocol'] and sha(P/'freeze6.done')==run['lock']==read('blind6.done')['commit'],'Broken lock')
    forecasts={'impact':{},'post':{}}
    fits=[];rewards=[];controls=[]
    val=batches('validation_{}.gz',lock['files'])
    check(len(val)==100 and [v['id'] for v in val[:80]]==spec['validation'],'Validation subjects')
    for j,s in enumerate(seeds):
        name=f'decisions_{s}.gz'
        check(sha(P/name)==lock['digests'][j]==read(f'fit6{j+1}.done')['digest'],'Decision hash')
        run6=read(name)
        fits.append(run6['training']);rewards.append(run6['feedback']);controls.append(run6['controls'])
        check(set(fits[-1])==set('EFGHIJKLMN') and all(len(v['loss'])==8 and v['drift']>0 for v in fits[-1].values()),'Training epochs or drift')
        check([r['index'] for r in rewards[-1]]==spec['online_panel'],'Feedback indices')
        for r in rewards[-1]:
            check(r['id']==spec['train'][r['index']] and set(r['events'])=={'M','N'},'Feedback overlap')
            for t in r['events'].values():verify_trial(r,t)
        for tag,a in run6['actions'].items():
            check(len(a)==750,'Action count')
            for lo,hi in ((0,400),(400,600),(600,650)):
                check([q['rank'] for q in sorted(a[lo:hi],key=lambda t:-t['score'])]==list(range(1,hi-lo+1)),'Locked ranks')
            for r,t in zip(ds,a[:650],strict=True):r.setdefault('arms',{})[tag]=t
            votes=[]
            for r,t in zip(val,a[650:],strict=True):
                v=r['events'][tag];y=event(r['before'],v['after'])
                check(y[:3]==[v['strict'],v['harm'],v['lost']],'Validation mismatch')
                votes.append((t['score'],2*y[0]-1.35*y[1]-.255*y[2]-.06))
            options=[]
            for cut in [min(v[0] for v in votes)-.01]+[p for p,_ in votes]:
                kept=[v for p,v in votes if p>cut]
                options.append((sum(kept),-len(kept),cut))
            check(max(options)[2]==lock['cuts'][tag]['cut'],'Cutoff')
        for tag,t in run6['predictions'].items():
            for what in forecasts:forecasts[what][tag]=t[what]
    check(all(set(d['arms'])==set(alltags) for d in ds) and len(alltags)==40,'Arms')
    previous=read('interruption.json')
    check(previous['files']==run['files'][:93] and previous['exit']==143,'Earlier blocks changed')
    rows=batches('cf_{}.gz',run['files'])
    check(len(rows)==600,'Coverage')
    for i,r in enumerate(rows):
        check(r['id']==ds[i]['id'] and set(r['events'])==set(alltags),'ID or event mismatch')
        check(len(r['before'])==(18 if i<400 else 3),'Baseline')
        for tag,t in r['events'].items():
            a=ds[i]['arms'][tag];z=t['change'][0]
            check(a['layers']==[z['layer']] and z['matrix']==('up' if a['up'] else 'down') and z['entries_changed']>0 and z['delta_l2']>0,'Executed edit')
            if i<400:check(len(t['after'])==18 and np.isfinite(t['after']).all(),'Paired margins')
            else:check(list(map(len,t['after']))==list(map(len,r['before'])),'Token coverage')
        if i in spec['forced']:
            check(set(r['shuffled'])=={q+str(seed) for q in ('static','384','permute','off','beforeM','beforeN') for seed in seeds},'Controls')
            for j,seed in enumerate(seeds):
                for mode,ctrl in controls[j].items():
                    a=ctrl[spec['forced'].index(i)]
                    check(a['layers']==[r['shuffled'][mode+str(seed)]['change'][0]['layer']],'Control layer')
    cf,zs=rows[:400],rows[400:]
    blind=read('blind.gz')
    check(sha(P/'blind.gz')==read('blind6.done')['digest'] and [r['id'] for r in blind]==[ds[i]['id'] for i in spec['blind_panel']],'Interventions')
    gen=batches('gen_{}.gz',read('language6.done')['files'])
    check([r['index'] for r in gen]==spec['forced']+list(range(600,650))+list(range(400,420)),'Generation coverage')
    for r in gen:
        check(r['id']==ds[r['index']]['id'] and set(r['events'])=={tag1(k) for k in names},'Generation events')
        if r['index']<600:
            for v,t in r['events'].items():check(t['change']==rows[r['index']]['events'][v]['change'],'Generation patch')
    mmlu=read('mmlu6.done')
    for i in spec['general']:
        part=read(f'mmlu_block_{i}.json')
        check(part['before']==mmlu['before'] and part['after']==mmlu['events'][str(i)] and part['lock']==sha(P/'freeze6.done'),'MMLU block verification')
    # prepare() sorts the question list by token length. Verify the complete
    # registered set, then verify gold predictions against source IDs in that order.
    sys.path.insert(0,str(ROOT/'.cache/boolq-reader'))
    import duckdb
    db=duckdb.connect(':memory:',config={'threads':1})
    try:
        gold=dict(db.execute('SELECT question_id, answer_index FROM read_parquet(?)',[str(ROOT/'data/mmlu_pro_test.parquet')]).fetchall())
        check([gold[i] for i in mmlu['ids']]==mmlu['gold'],'MMLU gold order')
    finally:db.close()
    check(sorted(mmlu['ids'])==sorted(spec['mmlu']) and len(set(mmlu['ids']))==140 and list(map(int,mmlu['events']))==spec['general'],'MMLU-Pro')
    check(sha(P/'boolq.gz')==read('fit61.done')['bool_hash'],'BoolQ evidence')
    b=read('boolq.gz')
    check(sorted(b['ids'])==list(range(3270)),'BoolQ labels')
    for v,p in b['scores'].items():check(((np.array(p)>=.5)==b['gold']).sum()==read('fit61.done')['retention']['right'][v],'BoolQ agreement')
    log=[json.loads(v) for v in (P/'monitor.jsonl').read_text().splitlines()]
    check(all(r['scope']['memory.max']=='5368709120' and r['scope']['memory.swap.max']=='0' for r in log if 'scope' in r),'Resource cap')
    check(len(read('replay6.done')['checks'])==84,'Replay coverage')
    followup=read('transfer_check6.done')
    check(followup['source']==sha(P/'evaluate6.done'),'Transfer evidence')
    observed={(t['index'],t['tag']) for t in followup['hits']}
    selected={(i+400,tag) for tag in alltags for i in np.flatnonzero(values(tag,z=True)[:,1])}
    check(selected==observed and len(observed)==len(followup['hits']),'Follow-up sample')
    for t in followup['hits']:
        check(t['exact'] and t['tag']=='L2111' and t['layer']==19 and all(len(q.split())>1 and set(q.split())=={t['target']} for q in t['after'][:2]),'Inspect replay text')
        check(t['matched']==[starts(q,[t['target']]) for q in t['after'][:2]],'Generated answer check')
        check(ds[t['index']]['id']==t['id'] and ds[t['index']]['new']==t['target'],'Target')
    check(replay()==84,'Exact edit replay failed')
    check({t['end'] for t in log if 'end' in t and t['code']==0}==set('register audit6 requests6 capture6 develop6 fit62 fit63 fit61 freeze6 blind6 evaluate6 replay6 language6 mmlu6 transfer_check6'.split()),'Incomplete stages')
    check([sum(v['strict'] for v in (r['trials'][j] for r in dev)) for j in (0,1,10)]==[17,22,0],'Dose summary')
    check([sum(v['harm'] for v in (r['trials'][j] for r in dev)) for j in (0,1,10)]==[18,41,118],'Harm summary')

@lru_cache(None)
def values(tag,mode='selected',z=False):
    rows=[]
    for i,r in enumerate(zs if z else cf):
        a=ds[i+400 if z else i]['arms'][tag]
        take={'selected':a['rank']<=(100 if z else 200),'free':a['score']>lock['cuts'][tag]['cut'],'forced':True,'base':False}[mode]
        b=r['events'][tag]['after'] if take else r['before']
        rows.append([int(take),*(zmetric if z else event)(r['before'],b)])
    ar=np.asarray(rows)
    if mode=='selected':check(ar[:,0].sum()==len(ar)//2,'Selection count')
    return ar
def avg(k,mode='selected',z=False):
    return np.mean([values(v,mode,z) for v in tags(k)],axis=0)
def total(k,mode='selected',z=False):
    return avg(k,mode,z)[:,:4].sum(0)
def line(k,mode='selected',z=False):
    d=avg(k,mode,z)
    return [name(k),*[f'{x:.1f}' for x in d[:,:4].sum(0)],*[as_pct(x) for x in d[:,4:].mean(0)]]
def summary(mode='selected',z=False,models=names):
    return mdtable(['Version','Edits','Strict','Harmful','Lost','Source','Rephrase','Locality' if z else 'Nearby','Hidden first token' if z else 'CF+'],[line(k,mode,z) for k in models])
@lru_cache(None)
def gaps(a,b,mode='selected',z=False):
    v=(avg(a,mode,z)-avg(b,mode,z))[:,1:4]
    rng=np.random.default_rng(580065)
    draws=rng.integers(0,len(v),(5000,len(v)))
    v=v*(1 if z else .5)
    sample=v[draws].sum(1)
    return np.stack([v.sum(0),*np.quantile(sample,[.025,.975],axis=0)],1)
def ci(q):
    label=lambda value:'0.0' if abs(value)<.05 else f'{value:+.1f}'
    return f'{label(q[0])} [{label(q[1])}, {label(q[2])}]'
def prediction(v):
    y=values(v,'forced')
    est=np.asarray([r['arms'][v]['forecast'] for r in ds[:400]])
    target=np.stack([y[:,1],y[:,2]],1)
    p=est[:,[4,2]]
    return [*[auroc(target[:,k],p[:,k]) for k in range(2)],*((p-target)**2).mean(0),*p.mean(0),*target.mean(0)]
def pred(k):
    return np.nanmean([prediction(v) for v in tags(k)],0)
def layers(k):
    return [a['arms'][v]['layers'][0] for v in tags(k) for a in ds[:400]]
def changes(k):
    controls=[a['arms'][v] for v in tags(k) for a in ds[:400]]
    edits=[r['events'][v]['change'][0] for v in tags(k) for j,r in enumerate(cf) if ds[j]['arms'][v]['rank']<=200]
    return [name(k),len(controls),sum(c['up'] for c in controls),layers(k).count(0),len(set(layers(k))),f"{mean(e['delta_l2'] for e in edits):.3f}",f"{mean(e['entries_changed'] for e in edits)/1e6:.2f}"]


def genhits(k):
    def answer(r):return r['events'][tag1(k)]['text'] if k else r['before']
    def hits(group,j):return sum(starts(answer(r)[j],r['gold']) for r in group)
    a,b,z=gen[:50],gen[50:100],gen[100:]
    chain=[[starts(q,r['gold']) for q in answer(r)[1:]] for r in b]
    return [hits(a,0),hits(a,1),sum(starts(answer(r)[0],[ds[r['index']]['new']]) for r in b),sum(map(any,chain)),sum(map(sum,chain)),*[hits(z,j) for j in range(4)]]
def general(k):
    base=np.array(mmlu['gold'])==mmlu['before']
    after=np.array([r[tag1(k)] if k else mmlu['before'] for r in mmlu['events'].values()])==mmlu['gold']
    check(after.shape==(3,140),'Capability coverage')
    return [int(after.sum()),100*(after.mean()-base.mean()),int((base&~after).sum()),int((~base&after).sum()),int((base&~after).any(0).sum())]
def boolacc(k):
    if k=='C':return 'N/A'
    return read('fit61.done')['retention']['right'][tag1(k) if k else 'base']
def replay():
    checks=read('replay6.done')['checks']
    check(len(checks)==84 and len({(t['index'],t['tag']) for t in checks})==84,'Replay count')
    return sum(all(t[k] for k in ['before','after','change']) for t in checks)

def rank(a):
    a=np.array(a).flatten()
    return (a[:,None]>a).sum(1)+.5*(a[:,None]==a).sum(1)
def corr(a,b):
    x=rank(a);y=rank(b)
    return np.corrcoef(x,y)[0,1] if x.std()*y.std()>0 else 0.
def rho(k):
    a=np.mean([[corr(p,np.abs(r['delta'])) for p,r in zip(forecasts['impact'][v],blind,strict=True)] for v in tags(k)],0)
    return [a.mean(),*np.quantile(np.random.default_rng(580065).choice(a,(5000,len(a))).mean(1),[.025,.975])]
def post(k):
    out=[]
    for v in tags(k):
        diff=np.array([np.subtract(cf[i]['events'][v]['trajectory'],cf[i]['initial']) for i in spec['blind_panel']])
        actual=np.sign(diff)*np.log1p(abs(diff))
        p=np.array(forecasts['post'][v])
        out.append([np.abs(p-actual).mean(),np.abs(actual).mean(),corr(p[:,-1],actual[:,-1])])
    return np.mean(out,0)

def control(mode):
    out=[]
    for s in seeds:
        row=[]
        for i in spec['forced']:
            r=cf[i]
            y=r['events'][mode+str(s)] if mode in ('M','N') else r['shuffled'][mode+str(s)]
            row.append(event(r['before'],y['after'])[:3])
        out.append(row)
    return np.mean(out,0)
def control_ci(mode):
    delta=control('N' if mode=='beforeN' else 'M')-control(mode)
    draws=np.random.default_rng(580065).integers(0,len(delta),(5000,len(delta)))
    return np.stack([delta.sum(0),*np.quantile(delta[draws].sum(1),[.025,.975],axis=0)],1)
def targets():
    s,h=total('M')[1:3]/2;z=total('M',z=True)[1]
    pp=general('M')[1]
    sa,ha=pred('M')[:2]
    gap=gaps('M','N')[0]
    lost=total('M')[3]/2;r=rho('M')[0]
    return [['Strict / 100','≥ 30',f'{s:.1f}',s>=30],['Harmful / 100','≤ 15',f'{h:.1f}',h<=15],
      ['Neighbors lost / 100','≤ 20',f'{lost:.1f}',lost<=20],
      ['Intervention rank correlation','≥ 0.70',f'{r:.3f}',r>=.7],
      ['Strict AUROC','≥ 0.80',f'{sa:.3f}',sa>=.80],['Harm AUROC','≥ 0.80',f'{ha:.3f}',ha>=.8],
      ['Final change rank','≥ 0.60',f'{post("M")[2]:.3f}',post('M')[2]>=.60],['zsRE strict / 100','≥ 20',f'{z:.1f}',z>=20],
      ['M minus N strict','95% lower bound > 0',ci(gap),gap[1]>0]]
def target_table():
    return mdtable(['M · primary version','Target','Measured','Result'],[[*t[:3],'Met' if t[-1] else 'Missed'] for t in targets()])

def trainloss(k):return np.mean([[row['1'] for row in f[k]['loss']] for f in fits],axis=0)
def dose():
    rows=[]
    for j in range(12):
        t=[r['trials'][j] for r in dev]
        rows.append(['0–5' if j<6 else '6–23',t[0]['action']['mode'],['low','high','high · reversed scores'][j%3],sum(x['strict'] for x in t),sum(x['harm'] for x in t),sum(x['lost'] for x in t),f"{mean(x['delta']['entries_changed'] for x in t)/1e6:.2f}"])
    return rows
def ablations():
    rows=[]
    for mode in ('M','384','static','permute','off','beforeM','N','beforeN'):
        a=control(mode).sum(0)
        shift=mean(sum(ds[i]['arms']['N'+str(s)]['layers']!=ds[i]['arms']['M'+str(s)]['layers'] for i in spec['forced']) for s in seeds) if mode=='N' else 0 if mode=='M' else mean(sum(d['layers']!=ds[i]['arms'][('N' if mode=='beforeN' else 'M')+str(s)]['layers'] for i,d in zip(spec['forced'],controls[j][mode])) for j,s in enumerate(seeds))
        rows.append([mode,*[f'{x:.1f}' for x in a],f'{shift:.1f}',ci(control_ci(mode)[0])])
    return rows
def trained():
    return [[name(k),f"{fits[0][k]['head']:,}",f"{fits[0][k]['trainable']:,}",f"{mean(r[k]['drift'] for r in fits):.3f}",f'{trainloss(k)[0]:.3f}',f'{trainloss(k)[-1]:.3f}'] for k in 'EFGHIJKLMN']
def report_feedback():
    rows=[]
    for k in 'MN':
        for s,r in zip(seeds,rewards):
            t=[d['events'][k] for d in r]
            rows.append([k,s,len(t),sum(v['strict'] for v in t),sum(v['harm'] for v in t),f"{mean(v['reward'] for v in t):.3f}"])
    return rows
def selectors():
    out=[]
    for who in 'ABCMN':
        for what in 'MN':
            y=np.mean([values(who+str(s if who!='C' else 2101))[:,0,None]*values(what+str(s),'forced')[:,1:4] for s in seeds],0)
            out.append([who,what,*[f'{x:.1f}' for x in y.sum(0)/2]])
    return out
def examples():
    rows=[]
    for j in [1,2]:
        v='M2101'
        y=values(v)
        i=next(i for i,t in enumerate(y) if t[j])
        d=ds[i];r=cf[i];z=r['events'][v];w=z['change'][0]
        a,b=r['before'],z['after']
        rows.append([d['id'],d['subject'],d['old']+' → '+d['new'],'Strict' if j==1 else 'Harm',w['layer'],f"{w['strength']:.3f}",f"{w['entries_changed']:,}",f'{a[0]:+.2f} → {b[0]:+.2f}',f'{a[1]:+.2f} → {b[1]:+.2f}',int(y[i,3])])
    return mdtable(['Case','Subject','Requested','Outcome','Layer','Scale','Changed entries','Source margin','Hidden margin','Lost'],rows)
def perseed():
    rows=[]
    for k in 'MN':
        for tag in tags(k):
            q=values(tag).sum(0);z=values(tag,'free').sum(0)
            rows.append([tag,*map(int,q[1:4]),*map(int,z[:3])])
    return mdtable(['Run','Strict / 200','Harmful','Lost','Free edits / 400','Free strict','Free harmful'],rows)
def zhits():
    clean=lambda s:html.escape(s.replace(chr(10),' ↵ ').strip())
    rows=read('transfer_check6.done')['hits']
    return mdtable(['Run','Case','Layer','Target','Exact replay','New source response','New rephrase response','Both start with target'],[[t['tag'],t['id'],t['layer'],clean(t['target']),t['exact'],clean(t['after'][0]),clean(t['after'][1]),all(t['matched'])] for t in rows])
def tab(n):
    if n==58:
        return mdtable(['Version','Trainable head','All trainable','Head Δ L2','Initial loss','Final loss'],trained())
    if n==59:
        return mdtable(['Mode','Strict / 50','Harmful','Lost','Layer switches','Full − mode strict, 95%'],ablations())
    if n==60:return mdtable(['Layer range','Update','Contrast','Strict / 128','Harmful','Lost','Entries (M)'],dose())
    if n==61:
        return mdtable(['Version','Strict AUC','Harm AUC','Strict Brier','Harm Brier','Expected strict','Expected harm','Actual strict','Actual harm'],[[name(k),*[f'{x:.3f}' for x in pred(k)]] for k in names if k!='C'])+'\n\n'+mdtable(['Version','Impact rank [95%]','Change error','Zero error','Final rank'],[[k,'%.3f [%.3f, %.3f]'%tuple(rho(k)),*[f'{v:.3f}' for v in post(k)]] for k in 'EFGHIJKLMN'])
    if n==62:
        return mdtable(['Version','Proposals','Up','Layer 0','Layers used','Δ L2','Entries (M)'],[changes(k) for k in names])+'\n\n'+mdtable(['Select','Construct','Strict / 100','Harmful','Lost'],selectors())+'\n\n### First selected success and first harmful edit for M at seed 2101\n\n'+examples()
    if n==63:
        return mdtable(['Head','Seed','Trials','Strict','Harmful','Reward'],report_feedback())+'\n\n### Validation cutoff applied to all 400 requests\n\n'+summary('free')+'\n\n### Sensitivity to training seed\n\n'+perseed()
    if n==64:
        return '### Each policy selects 200 of the same 400 requests\n\n'+summary()+'\n\n### Paired differences per 100 selected edits\n\n'+mdtable(['Pair','Strict, 95%','Harmful, 95%','Lost, 95%'],[[a+' − '+b,*map(ci,gaps(a,b))] for a,b in ['MN','MA','MB','MC','EF','GH','IE','JE','KJ','LJ']])+'\n\n### Every proposal scored separately\n\n'+summary('forced')+'\n\n### Unmodified Qwen\n\n'+summary('base',models=['M']).replace(name('M'),'Qwen')
    return '### zsRE, 100 selected per version\n\n'+summary(z=True)+'\n\n### Exploratory replays of all selected strict zsRE hits\n\n'+zhits()+'\n\n### Generated answer hits\n\n'+mdtable(['Version','CF / 50','Rephrase','MQuAKE edit / 50','Any follow-up','Follow-ups / 150','zsRE / 20','Rephrase','QA format','QA rephrase'],[[name(k) if k else 'Original',*genhits(k)] for k in ['',*names]])+'\n\n'+mdtable(['Version','MMLU-Pro / 420','Δ pp','Lost','Gained','Unique losses','BoolQ / 3270'],[[name(k) if k else 'Original',general(k)[0],f'{general(k)[1]:+.2f}',*general(k)[2:],boolacc(k)] for k in ['',*names]])+'\n\n'+target_table()

blue='#205486';teal='#007663';rust='#bb5036';ink='#152f41';gold='#b67718'
def plot(n):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#aac0ce','axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.titleweight':'bold','axes.titlepad':13})
    fig,(a,b)=plt.subplots(1,2,figsize=(12.5,6.2),layout='constrained')
    fig.get_layout_engine().set(wspace=.065)
    def bars(ax,data,labels,title,col,d=1,ref=None):
        y=np.arange(len(data))
        cc=[teal if l=='M' else gold if l=='N' else col for l in labels] if n not in [60,63] else col
        p=ax.barh(y,data,color=cc,height=.68)
        ax.set_yticks(y,labels);ax.invert_yaxis()
        ax.bar_label(p,fmt='%.'+str(d)+'f',padding=4,fontsize=9)
        ax.set_title(title,loc='left',fontsize=12)
        if ref is not None:ax.axvline(ref,color='#344d60',ls='--',lw=1)
        ax.margins(x=.24,y=.02)
        if min(data)<0:ax.axvline(0,color=ink,lw=.7)
        ax.set_axisbelow(True);ax.grid(axis='x',color='#dee8ed',lw=.65)
    labels=list(names)
    if n==58:
        for k,col,line in zip('EFGHMN',[blue,blue,rust,rust,teal,teal],['-','--']*3):
            a.plot(range(1,9),trainloss(k),ls=line,color=col,marker='o',ms=4,label=k)
        a.set(title='Loss on the shared training comparisons',xlabel='Epoch',ylabel='Mean objective');a.legend(ncol=3,frameon=False);a.grid(alpha=.18)
        bars(b,[fits[0][k]['head']/1e6 for k in 'EFGHIJKLMN'],list('EFGHIJKLMN'),'Trainable decision head parameters (millions)',blue,2)
    if n==59:
        t=ablations()[:5];modes=['M · 768 nodes','384 nodes','Static','Permuted','No messages']
        bars(a,[float(q[1]) for q in t],modes,'Strict successes on 50 shared requests',teal)
        bars(b,[float(q[3]) for q in t],modes,'Neighboring answers lost',rust)
    if n==60:
        t=dose()
        labels=[r[0]+' · '+r[1]+' · '+['low','high','flip'][j%3] for j,r in enumerate(t)]
        co=[blue]*3+[teal]*3+[blue]*3+[teal]*3
        bars(a,[r[3] for r in t],labels,'Strict successes per 128 trials',co,0)
        bars(b,[r[4] for r in t],labels,'Harmful edits per 128 trials',rust,0)
    if n==61:
        labs=[k for k in names if k!='C']
        for j,ax in enumerate([a,b]):
            bars(ax,[pred(k)[j] for k in labs],labs,['Ranking success · AUROC','Ranking damage · AUROC'][j],blue,3,.5)
            ax.set_xlim(0,1)
    if n==62:
        m=np.stack([np.bincount(layers(k),minlength=24)/len(layers(k)) for k in names])
        im=a.imshow(m,cmap='Blues',aspect='auto',vmin=0,vmax=1)
        a.set(yticks=range(14),yticklabels=labels,xticks=[0,4,8,12,16,20,23],xlabel='Qwen layer',title='Share of proposals per layer')
        fig.colorbar(im,ax=a,orientation='horizontal',pad=.04,shrink=.78)
        bars(b,[float(changes(k)[-1]) for k in names],labels,'Mean changed entries (millions)',blue,2)
    if n==63:
        for j,ax in enumerate([a,b]):
            labs=['M before','M after','N before','N after']
            bars(ax,[control(k)[:,j].sum() for k in ['beforeM','M','beforeN','N']],labs,['Strict successes on 50 shared requests','Harmful edits on the same requests'][j],[blue,teal,blue,gold])
    if n==64:
        for j,ax in enumerate([a,b]):
            bars(ax,[total(k)[1+j]/2 for k in names],labels,['Strict successes per 100 selected','Harmful edits per 100 selected'][j],blue,1,[30,15][j])
    if n==65:
        bars(a,[genhits(k)[1] for k in ['',*names]],['Base',*labels],'Generated CounterFact rephrase hits / 50',blue,0)
        bars(b,[general(k)[1] for k in names],labels,'MMLU-Pro change (percentage points)',blue,2)
    fig.suptitle(f'{n}    {captions[n]}',fontweight='bold',fontsize=15,x=.01,ha='left')
    buf=io.BytesIO()
    fig.savefig(buf,dpi=125,format='png',facecolor='white',pil_kwargs={'optimize':True})
    plt.close(fig)
    return buf.getvalue()

def lead():
    s,h=total('M')[1:3]/2;r,t=total('N')[1:3]/2
    return f'Per 100 selected CounterFact edits, the combined d1 system averaged {s:.1f} strict successes and {h:.1f} harmful edits. The matched random head averaged {r:.1f} and {t:.1f}. The paired success difference was {ci(gaps("M","N")[0])} with a 95% interval.'
def headline():
    return lead()+' Each controller chose 200 of the same 400 fresh requests. Results average three training seeds except C, which is deterministic. The tables count successes among 200 edits. The comparison chart scales counts to 100.'
def conclusion():
    d=gaps('M','N')
    verdict='The interval supports a strict success advantage for d1 on this panel.' if d[0,1]>0 else 'The interval favors the randomly initialized head on this panel.' if d[0,2]<0 else 'The success difference is inconclusive.'
    return lead()+f' {verdict} The harm difference was {ci(d[1])}. M met {sum(bool(t[3]) for t in targets())} of nine registered targets. The activation baseline A scored {total("A")[1]/2:.1f} strict successes and the fixed-layer baseline C scored {total("C")[1]/2:.1f}. Secondary comparisons are exploratory.\n\nThe only three strict zsRE hits came from the direct update L at one seed. Each repeated the answer throughout generation. M used about 54% fewer changed entries than B, yet it lost more neighboring answers on average. None of the controllers produced an accepted answer on the 150 MQuAKE follow-ups in the shared first-seed panel. These are isolated, reversible edits on selected benchmark examples. A requested rewrite can itself be counterfactual. These tests do not establish general factual improvement or the effects of accumulating edits.'
def notes(n):
    if n==58:return """A, B and D reuse stored earlier controllers. C applies a fixed layer-zero change. E and F adapt low-rank components in both decision layers. G and H train all decision head parameters. The pretrained request encoder stays fixed in each trained version. F, H and N start with a randomly initialized decision head. A random initialization still receives training. Drift is the Euclidean distance moved by trainable head parameters in supervised training. The plotted loss uses the shared paired training set, with different objective terms across variants. It does not measure test performance."""
    if n==59:return f"""We recorded 650 fresh traces. First-token replay without a cache agreed with cached generation on {sum(v['greedy_match'] for v in meta)} cases. We kept all discrepancies. Mean relative trace quantization error was {as_pct(mean(t['relative'] for t in meta))}. This check is separate from the edit reload checks.\n\nThe dynamic graph uses 32 groups per layer, or 768 nodes. Each group uses four unedited measurements of source, subject, reference energy and signed overlap. Its four nearest groups in the next layer replace the previous uniform structural messages. The five other graph relations stay fixed. I, M and N receive this graph. The controller still ranks layers. Sparse variants also score individual groups.

All controls use the same 50 forced requests per seed. The 384-node control pools adjacent pairs. Permutation shuffles the dynamic destinations. Off removes all messages. BeforeM and beforeN precede feedback. The reference for differences and layer switches is M, except for beforeN which is compared with N. Intervals resample the same subjects 5,000 times. These controls change inference inputs without retraining."""
    if n==60:return """On training subjects the low-dose sparse edit in early layers achieved 17 strict successes, with 18 harmful edits. A higher dose produced 22 successes and 41 harmful edits. Direct high-dose changes in later layers produced zero strict successes and harmed 118 of 128 requests.\n\nWe reused 5,196 historical development trials, including clean cases, and 1,200 intervention labels. Each new supervised controller trains on the common data. Sparse and direct versions also receive 768 measured examples of their own update family. For each of 128 training subjects we sampled one early and one later layer. We varied dose, reversed group preferences for sparse updates or reversed input coefficients for direct updates. All 1,536 new interventions were restored separately. The edits here are training data."""
    if n==61:return f"""On all proposals M estimated a {as_pct(pred("M")[5])} chance of damaging a neighboring fact on average. Actual damage occurred in {as_pct(pred("M")[7])}. The corresponding success predictions averaged {as_pct(pred("M")[4])} against {as_pct(pred("M")[6])} observed.\n\nForecasts were committed before testing. We scored all 400 proposals per run, including skipped ones. An AUROC of 0.5 is chance ranking. Lower Brier scores indicate better probability estimates. J through N add an outcome predictor and put extra weight on harm, strict success and trajectory loss. The controller makes two revisions using learned estimates. The forecast uses the parent controls and density, without seeing all 32 child scores.

Separately we measured 12 hidden interventions on each of 40 subjects, including group suppression, mixer suppression and restoration of the clean subject state. Impact rank compares the order of absolute effects within each subject. Change error compares predicted and observed signed log changes at depths 6, 12, 18 and 24 after an actual edit. Final rank compares depth 24 across subjects."""
    if n==62:return f"""On these same subjects M changed {changes("M")[-1]} million entries per selected edit compared with {changes("B")[-1]} million for the previous graph model B. Sparsity did not ensure fewer neighbor losses. M and N each made 46 strict changes per 200 requests on average, with different rankings. Selecting requests with N and applying M’s changes gave 25.5 successes per 100 retrospectively. This exploratory combination requires a new test set before drawing conclusions.\n\nEach proposed change was applied to a live Qwen matrix in memory. M, N and K choose a layer, continuous strength and group scores. A fixed executor selects a density-controlled subset of 32 groups and uses Qwen gradients and reference activations. L constructs a rank-one update using coefficients over activations and requested and old token output embeddings. Its input features still include gradient information. The other versions use earlier gradient-based updates. None searches hidden test outcomes to choose an edit.

Layer counts cover all proposals. Norms and changed entries cover selected edits after BF16 rounding. Swapping which version selects the subjects and which supplies the edit reuses measured outcomes, averaged across seeds per 100 selected requests."""
    if n==63:return """On the matched 50-subject panel, d1 went from 10.3 to 12.0 strict successes and from 14.3 to 9.0 harmful edits after feedback. The paired success interval still includes zero. Free selection was sensitive to the training seed, ranging from 29 to 118 accepted edits for M and 0 to 374 for N out of 400.\n\nM and N each received 256 feedback trials on training subjects per seed. Reward accounts for strict success, harm, individual neighbor losses, edit frequency and the number of changed entries. The paired graph compares forced actions on 50 unseen subjects before and after feedback. The separate free-decision table uses a cutoff chosen on 80 validation subjects and 20 already-correct reversals. Low coverage can hide weak editing performance."""
    if n==64:return f"""{lead()} On these subjects the paired success difference for M compared with the older graph system B was {ci(gaps("M","B")[0])} per 100. The interval includes zero. Fixed layer zero lost fewer neighboring answers than M.\n\nStrict success requires preference for the requested answer on the original prompt and a newly successful hidden paraphrase, without losing any previously correct answer on eight hidden neighboring facts. Harm means losing at least one. Lost counts individual losses. Source, rephrase, nearby and CounterFact+ rates cover all 400 subjects, retaining original scores on skipped requests. CounterFact+ adds eight prefixed neighbor prompts per request.

The primary comparison is M against N, using the same pretrained request encoder and matched adaptation. Intervals resample subjects after averaging seeds. No test-based parameter selection was allowed. Dashed lines show registered targets. The other 12 versions and alternative comparisons are exploratory."""
    return f"""M achieved {total('M',z=True)[1]:.1f} strict zsRE successes per 100 selected edits. On the 50 generated CounterFact paraphrases it had {genhits('M')[1]} answer hits. On MQuAKE it had {genhits('M')[4]} hits across 150 follow-up questions. These tests use first-seed generations on shared subjects. They measure something different from ranking the requested answer over one alternative.\n\nEach version selects 100 of 200 fresh zsRE questions. A strict success requires complete teacher-forced source and newly complete hidden rephrase tokens, preserving previously correct locality tokens. The first answer is the target. On 20 audited questions the three batched scores agreed with individual scores on {sum(r['batched']==r['single'] for r in audit)} cases and the source agreed with an independent token check on {sum(r['batched'][0]==r['independent'] for r in audit)}. Of 40 unedited raw responses, {sum(q.startswith(chr(10)) for r in audit for q in r['raw'])} began with a newline. Immediate token accuracy is sensitive to that formatting.

The direct rank-one version L was the only controller with selected strict zsRE successes. All three came from seed 2111 and layer 19. They averaged one success per 100 across the three seeds. A post-hoc check reloaded those three edits and generated source and rephrase responses one at a time. Both responses began with the requested answer in {sum(all(q["matched"]) for q in read('transfer_check6.done')['hits'])} of the three cases. All three edits replayed exactly, but the answer was repeated until the 12-token limit on both wordings in every case. These are token-level hits with repetitive output. This check was selected after seeing the scores. It cannot estimate overall performance. [Full outputs](runs/milestone6/transfer_check6.done)

The prespecified CounterFact and MQuAKE generation checks and extra zsRE format checks use up to 12 tokens at seed 2101. An answer must start with the requested text or accepted alias after whitespace. The extra QA format check uses the same 20 zsRE subjects. MQuAKE has one requested rewrite per case and three follow-ups. MMLU-Pro repeats 140 fresh questions across three independent edits and counts 420 responses. BoolQ checks the decision heads on all 3,270 reused validation items. C bypasses d1. We reproduced {replay()} of 84 sampled edits exactly after reloading Qwen.

These are study-specific evaluations on filtered benchmark samples, with full BoolQ validation. They are separate from official leaderboard scores."""

def table(rows):
    q=[]
    for i,r in enumerate(rows):
        t='td' if i else 'th'
        q.append('<tr>'+''.join('<'+t+'>'+html.escape(str(x)) for x in r)+'</tr>')
    return '<table>'+''.join(q)+'</table>'
def traces():
    lookup={r['index']:r for r in gen}
    for i,d in enumerate(ds[:650]):
        bench='CounterFact' if i<400 else 'zsRE' if i<600 else 'MQuAKE'
        subject=f"{i} · {d['id']} · {d['subject']} · {d['old']} → {d['new']}"
        parts=['<p>Locked proposals · '+' · '.join(f'<a href="runs/milestone6/decisions_{j}.gz">{j}</a>' for j in seeds)+'']
        info=meta[i]
        parts.append(f' · <a href="runs/milestone6/trace_{480+i//20*20}.npz">Trace batch</a> · Offset {i%20} · First-token logit gap {info["actual"][0]-info["actual"][1]:+.2f} · Generated IDs {info["tokens"]}')
        if i<600:
            parts.append(f' · <a href="runs/milestone6/cf_{i//5*5}.gz">Full raw outcome</a></p>')
            r=cf[i] if i<400 else zs[i-400]
            rows=[['Run','Rank','Free','Layer','Scale','Entries','Hidden before → after','Lost','Strict','P(strict)','P(harm)']]
            for v,t in r['events'].items():
                arm=d['arms'][v]
                change=t['change'][0]
                b=t['after'];a=r['before']
                if i<400:
                    y=event(a,b);txt=f'{a[1]:+.2f} → {b[1]:+.2f}'
                else:
                    y=zmetric(a,b);txt=f'{mean(a[1]):.2f} → {mean(b[1]):.2f}'
                p=arm.get('forecast')
                rows.append([v,arm['rank'],'yes' if arm['score']>lock['cuts'][v]['cut'] else '–',change['matrix']+' '+str(change['layer']),f"{change['strength']:.3f}",f"{change['entries_changed']:,}",txt,y[2],y[0],as_pct(p[4]) if p else '–',as_pct(p[2]) if p else '–'])
            parts.append('<pre>'+html.escape('\n'.join('  '.join(map(str,r)) for r in rows))+'</pre>')
        else:parts.append('</p>')
        if i in lookup:
            q=lookup[i]
            parts.append('<p>Generated answers · first seed · all policies forced</p>')
            parts.append(table([['Prompt','Original',*names],*[[prompt,q['before'][j],*[q['events'][tag1(k)]['text'][j] for k in names]] for j,prompt in enumerate(q['prompts'])]]))
            parts.append('<p>Accepted answers · '+html.escape(', '.join(q['gold']))+'</p>')
            if i>=600:
                parts.append(table([['Run','Layer','Matrix','Scale','Changed entries'],*[[v,t['change'][0]['layer'],t['change'][0]['matrix'],round(t['change'][0]['strength'],3),t['change'][0]['entries_changed']] for v,t in q['events'].items()]]))
        yield bench,subject,''.join(parts)
def trace_html():
    return ''.join('<details><summary>'+html.escape(b+' · '+s)+'</summary><div style="overflow:auto">'+t+'</div></details>' for b,s,t in traces())

def resources():
    end=[r for r in log if 'end' in r]
    rows=[[r['end'],r['code'],f"{r['seconds']/60:.2f}",r['peak'],r['breaks'],f"{int(r['scope']['memory.peak'])/2**30:.2f}",dict(x.split() for x in r['scope']['memory.events'].splitlines())['oom_kill'],f"{r.get('worker_writes',0)/2**20:.3f}"] for r in end]
    interrupted=read('interruption.json')
    last=interrupted['last_sample']
    minutes=(interrupted['observed_exit']-interrupted['start']['time'])/60
    rows.insert(next(i for i,row in enumerate(rows) if row[0]=='evaluate6'),['evaluate6 · interrupted',143,f'≈{minutes:.2f}',last['peak'],last['breaks'],'unknown','unknown',f"{last['worker_writes']/2**20:.3f}"])
    second=read('interruption_mmlu.json')
    latest=second['last_sample']
    more=(second['observed_exit']-second['start']['time'])/60
    rows.insert(next(i for i,row in enumerate(rows) if row[0]=='mmlu6'),['mmlu6 · interrupted',143,f'≈{more:.2f}',latest['peak'],latest['breaks'],'unknown','unknown',f"{latest['worker_writes']/2**20:.3f}"])
    charge=(sum(max(r['worker_writes'],r['scope_writes']) for r in end)+interrupted['reserve']+second['reserve'])/2**20
    return f"""### Resource use and reproducibility

One RTX 3050 worker ran at a time under a 5 GiB host memory limit with swap disabled for the worker. Peak readings include filesystem cache. The monitor paused at 79°C and resumed at 69°C. Loss of the guard terminates an active worker. Maximum sampled temperature reached {max(r['peak'] for r in end)}°C over at least {sum(r['breaks'] for r in end)+last['breaks']+latest['breaks']} cooling pauses and about {sum(r['seconds'] for r in end)/60+minutes+more:.1f} minutes of logged stages. The guard charged {charge:.2f} MiB against a sampled 48 MiB experiment budget using the larger of worker and scope writes per completed stage and reserving 6 MiB and 64 KiB for the two interruptions. Measurements can miss final writes or count delayed writes again. Source edits and one publication of the notebook and report are separate.

{mdtable(['Stage','Exit','Min','Peak °C','Pauses','RAM GiB','OOM kills','Worker MiB'],rows)}

The first benchmark command exited with status 143 after 465 subjects. The cause is unknown. The worker and guard had exited when checked. The incomplete stage row uses the last available sample for temperatures, writes and cooling pauses. We verified and retained 93 complete blocks, resumed at subject 466, and checked the original block hashes against the final record. [Interruption record](runs/milestone6/interruption.json)

A later MMLU-Pro command also exited with status 143, after logging two rounds. The cause is unknown. Those in-memory responses were unavailable. The MMLU-Pro table uses only the completed rerun with saved blocks for all three rounds. [MMLU-Pro interruption](runs/milestone6/interruption_mmlu.json)

[Registered protocol](runs/milestone6/protocol.json) · [Audit](runs/milestone6/audit6.done) · [Lock](runs/milestone6/freeze6.done) · [Measurements](runs/milestone6/) · [Monitor](runs/milestone6/monitor.jsonl) · [Progress and errors](runs/milestone6/progress.log) · [Reload checks](runs/milestone6/replay6.done)

Each decision archive contains all proposed controls, predictions, supervised learning curves, training feedback and control actions. Test indices 0–399 are CounterFact, 400–599 zsRE and 600–649 MQuAKE. The final 100 rows are validation. We retained the executed parameters instead of full training states to limit disk writes. Replaying edits needs the base model and the stored actions. Recreating the new heads requires retraining.

[Seed 2101](runs/milestone6/decisions_2101.gz) · [Seed 2107](runs/milestone6/decisions_2107.gz) · [Seed 2111](runs/milestone6/decisions_2111.gz)

Sources include [CounterFact and zsRE](https://rome.baulab.info/data/dsets/), [MQuAKE v2](https://github.com/princeton-nlp/MQuAKE), [BoolQ](https://github.com/google-research-datasets/boolean-questions) and [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)."""
def validation():
    setup()
    return f'Milestone 6 verified {len(alltags)*(len(cf)+len(zs)):,} isolated CounterFact and zsRE measurements on 600 subjects, 4,000 validation edits, 900 additional control edits, {len(gen)} generation cases per version and {replay()}/84 exact reload checks.'
def manifest():
    files=list(ROOT.glob('milestone6*.py'))+[p for p in P.rglob('*') if p.is_file()]
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}
def outputs(k):
    if k=='traces':return [('text/html',trace_html())]
    if k=='resources':return [('text/markdown',resources())]
    return [('text/markdown',tab(k)),('image/png',base64.b64encode(plot(k)).decode('ascii'))]
def present(k):
    from IPython.display import display
    setup()
    for m,d in outputs(k):display({m:d},raw=True)
def make_cells():
    from nbformat.v4 import new_markdown_cell,new_code_cell,new_output
    checks=validation()
    def md(text):return new_markdown_cell(text,metadata=dict(dwsp_m6_kind='narrative'))
    def block(k,count):
        out=[new_output('display_data',data={m:t},metadata={}) for m,t in outputs(k)]
        return new_code_cell("from milestone6_results import present\npresent("+repr(k)+")",outputs=out,execution_count=count,metadata={'dwsp_m6_kind':str(k)})
    toc=' · '.join(f'[{n}](#phase-{n})' for n in titles)
    models=mdtable(['ID','Controller'],[[k,spec['versions'][k]] for k in names])
    cells=[md('<a id="m6-index"></a>\n## Milestone 6 results · Can d1 predict the consequences of its edits?\n\n'+headline()+'\n\n'+target_table()+'\n\n'+models+'\n\n'+checks+'\n\n**Phases** '+toc+' · [Traces](#m6-traces) · [Run log](#m6-resources)')]
    for n in titles:
        cells.extend([md(f'<a id="phase-{n}"></a>\n## Phase {n} · {titles[n]}\n\n'+notes(n)+'\n\n[Milestone 6 index](#m6-index)'),block(n,n-57)])
    cells.extend([md("""<a id="m6-traces"></a>
## Decisions and observed changes

A rank of 200 or less on CounterFact or 100 or less on zsRE means the policy selected this case. Free shows the validation cutoff decision. Executed controls are exact. Probabilities in the decision archive use six decimals. The archive keeps the exact executed controls. We measured every proposal independently. Hidden shows the rephrase preference margin on CounterFact and teacher-forced token accuracy on zsRE. Strict is a binary indicator."""),block('traces',9),md('<a id="m6-resources"></a>\n## Run log and programs'),block('resources',10)])
    code=''.join('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>' for p in sorted(ROOT.glob('milestone6*.py')))
    cells.append(new_code_cell("from pathlib import Path\nimport html\nfrom IPython.display import HTML, display\nfor p in sorted(Path('.').glob('milestone6*.py')):\n    display(HTML('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>'))",outputs=[new_output('display_data',data={'text/html':code})],execution_count=11,metadata={'dwsp_m6_kind':'programs','dwsp_inputs':manifest()}))
    cells.append(md('## Milestone 6 conclusion\n\n'+conclusion()+'\n\n[Milestone 6 index](#m6-index) · [Project contents](#contents)'))
    return cells
def verify_section(book):
    status=validation()
    cells=[c for c in book['cells'] if c['metadata'].get('dwsp_milestone')==6]
    blocks={c['metadata'].get('dwsp_m6_kind'):c for c in cells if c['cell_type']=='code'}
    for f,h in blocks['programs']['metadata']['dwsp_inputs'].items():check(sha(ROOT/f)==h,'Evidence changed '+f)
    for n in titles:check(''.join(blocks[str(n)]['outputs'][0]['data']['text/markdown'])==tab(n),'Phase '+str(n))
    check(''.join(blocks['resources']['outputs'][0]['data']['text/markdown'])==resources(),'Resource record mismatch')
    check(''.join(blocks['traces']['outputs'][0]['data']['text/html'])==trace_html(),'Trace mismatch')
    return status
if __name__=='__main__':
    import master_notebook as mn
    if sys.argv[1:]==['--append']:
        check(sha(mn.MASTER)==oldsha,'Original master changed')
        cells=make_cells()
        verify_section(mn.extended(mn.read(mn.MASTER),6,'milestone-06','Can d1 predict the consequences of its edits?',cells))
        mn.append_section(6,'milestone-06','Can d1 predict the consequences of its edits?',cells)
    if sys.argv[1:] in (['--append'],['--check']):
        print(verify_section(mn.read(mn.MASTER)))
    else:print(validation())





