"""Offline reconstruction and verification of Milestone 9, without model execution."""
import base64,gzip,html,io,json,sys
from functools import lru_cache
from pathlib import Path
from statistics import mean
from collections import Counter
import numpy as np
from milestone2_results import check,sha,auroc,mdtable,starts,as_pct
ROOT=Path(__file__).resolve().parent
P=ROOT/'runs/milestone9'
oldsha='21535f61cb8150202d21b4a62af413c353fbff84607606f408d4393f85699fd0'
spec=json.loads((P/'protocol.json').read_text())
names=spec['versions']
seeds=spec['seeds']
import hashlib
from milestone9_calibration import canonical_tag, adjusted, calibrate, thresholds
titles={82:'Locked design and power',83:'Independent evaluation',84:'Matched editing methods',85:'Reproducibility and transfer',86:'Evidence and limits'}
def read(name):
    path=P/name
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes())
def tags(k):
    return [k+str(s) for s in seeds]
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
    global meta,dev
    check(sha(P/'protocol.json')==read('register.done')['sha'],'Registration')
    for f,h in spec['hashes'].items():check(sha(ROOT/'data'/f)==h,'Dataset '+f)
    check(read('../../data/mquake_v2.json.gz')['sha']==spec['mqhash'],'Multi-hop source')
    check(len(set(spec['train']+spec['validation']+spec['cf']))==1280,'CounterFact splits')
    check(sha(P/'requests.safetensors')==read('requests9.done')['hash'],'d1 requests')
    meta=[];dev=[]
    for key in ('capture9','develop6'):
        record=read(key+'.done' if key=='capture9' else '../milestone6/develop6.done')
        for j,digest in enumerate(record.get('files',record.get('hashes'))):
            p=P/(f'trace_{480+j*20}.npz' if key=='capture9' else f'../milestone6/dev_{j*20}.npz')
            check(sha(p)==digest,'Changed block '+str(p))
            with np.load(p) as z:
                check(z['fine'].shape[1:]==(24,32,4),'Channel traces')
                if key=='capture9':meta.extend(json.loads(gzip.decompress(z['meta'].tobytes())))
                else:dev.extend(json.loads(gzip.decompress(z['rows'].tobytes())))
    check([r['index'] for r in dev]==record['panel'] and len(dev)==128,'Development')
    for r in dev:
        check(r['id']==spec['train'][r['index']] and len(r['trials'])==12,'Training-only edits')
        for t in r['trials']:verify_trial(r,t)
    check([r['id'] for r in meta]==[r['id'] for r in ds],'Trace keys')
def verify_trial(row,t):
    check(event(row['before'],t['margins'])[:3]==[t['strict'],t['harm'],t['lost']],'Training outcome mismatch')
    check(t['delta']['entries_changed']>0,'Empty edit')

def dose_check():
    global dose
    check(sha(P/'../milestone8/freeze8.done')==spec['previous_lock'],'Prior lock')
    check(sha(P/'../milestone7/decisions_2101.gz')==read('../milestone7/freeze7.done')['digests'][0],'Parent proposals')
    parents={t['index']:t for t in read('../milestone7/decisions_2101.gz')['feedback']}
    check(sha(P/'../milestone8/dose8.done')==spec['dose_hash'],'Dose receipt')
    info=read('../milestone8/dose8.done')
    dose=batches('../milestone8/dose_{}.gz',info['files'])
    check([r['index'] for r in dose]==spec['dose'] and len(set(spec['dose']))==160,'Dose coverage')
    for j,r in enumerate(dose):
        i=r['index'];src='MN'[j%2]
        check(r['source']==src and parents[i]['id']==r['id']==spec['train'][i],'Dose parent')
        parent=parents[i]['events'][src]['action']
        q=read(f'../phase15/train/{i:04}.json')
        g=q['groups'];texts=g['rewrite']+g['blind_paraphrases']+g['blind_neighbors'][:2]
        check([z[1].rstrip() for z in texts]==r['prompts'] and [z[2].strip() for z in texts]==r['targets'],'Training text prompts')
        for t in [r,*r['trials']]:
            check([starts(a,[gold]) for a,gold in zip(t['text'],r['targets'],strict=True)]==t['hits'],'Greedy training labels')
        for v,t in zip(info['levels'],r['trials'],strict=True):
            verify_trial(r,t)
            act=json.loads(json.dumps(parent));act['params'][0][10]=v
            check(t['action']==act and t['delta']['layer']==act['layers'][0],'Only strength varies')
        st=[t['delta']['strength'] for t in r['trials']]
        check(st[0]<st[1]<st[2],'Strength order')

@lru_cache(None)
def setup():
    global ds,cf,zs,gen,lock,log,mmlu,blind,forecasts,fits,rewards,val
    ds=dataset()
    norm=lambda d:' '.join(d['subject'].casefold().split())
    subjects=set(map(norm,ds))
    check(len(subjects)==1050,'Duplicate subjects')
    for phase in (3,4,5):
        check(subjects.isdisjoint(map(norm,read('../milestone%d/actions.gz'%phase)[:320])),'Earlier subjects')
    import milestone6_results as old
    check(subjects.isdisjoint(map(norm,old.dataset())),'Repeated M6 subject')
    import milestone7_results as last
    check(subjects.isdisjoint(map(norm,last.dataset())),'Repeated M7 subject')
    check(spec['previous_book']==oldsha,'Initial notebook')
    import milestone8_results as prev8
    check(subjects.isdisjoint(map(norm,prev8.dataset())),'Repeated M8 subject')
    for phase in range(1,9):
        check(set(spec['mmlu']).isdisjoint(read('../milestone%d/protocol.json'%phase)['mmlu']),'MMLU-Pro overlap')
    check_training();dose_check()
    raw={}
    lock=read('freeze9.done')
    run=read('evaluate9.done')
    check(sha(P/'protocol.json')==lock['protocol'] and sha(P/'freeze9.done')==run['lock']==read('blind9.done')['commit'],'Broken lock')
    forecasts={'impact':{},'post':{}}
    fits=[];rewards=[]
    val=batches('validation_{}.gz',lock['files'])
    check(len(val)==100 and [v['id'] for v in val[:80]]==spec['validation'],'Validation subjects')
    for j,s in enumerate(seeds):
        name=f'decisions_{s}.gz'
        check(sha(P/name)==lock['digests'][j]==read(f'fit9{j+1}.done')['digest'],'Decision hash')
        run9=read(name)
        fits.append(run9['training']);rewards.append(run9['feedback'])
        check(set(fits[-1])==set('MNAEFG') and all(len(fits[-1][k]['loss'])==8 and fits[-1][k]['drift']>0 for k in 'MN'),'Training epochs or drift')
        check(all(len(fits[-1][k])==(16 if k in 'AB' else 12) and np.isfinite(fits[-1][k]).all() for k in 'AEFG'),'Training history')
        check([r['index'] for r in rewards[-1]]==spec['online_panel'],'Feedback indices')
        for r in rewards[-1]:
            check(r['id']==spec['train'][r['index']] and set(r['events'])=={'M','N'},'Feedback overlap')
            for t in r['events'].values():verify_trial(r,t)
        check(set(run9['actions'])=={k+str(s) for k in 'AEFG'},'Independent actions')
        raw.update(run9['actions'])
        for tag,t in run9['predictions'].items():
            for what in forecasts:forecasts[what][tag]=t[what]
    unique=set(raw)
    for tag in alltags:
        raw[tag]=raw[canonical_tag(tag)]
        for what in forecasts:forecasts[what][tag]=forecasts[what][canonical_tag(tag)]
    check(len(unique)==12 and len(raw)==12,'Policy coverage')
    for r in val:
        check(set(r['events'])==unique,'Validation coverage')
        for t in r['events'].values():
            check(event(r['before'],t['after'])[:3]==[t['strict'],t['harm'],t['lost']],'Validation labels')
    coefs=calibrate(raw,val[:40])
    check(coefs==lock['calibration'],'Calibration split')
    final=adjusted(raw,coefs)
    check(hashlib.sha256(json.dumps(final,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==lock['final_hash'],'Locked decisions')
    check(thresholds(final,val)==lock['cuts'],'Cutoffs')
    for tag,a in final.items():
        check(len(a)==1150,'Action count')
        for lo,hi in ((0,800),(800,1000),(1000,1050)):
            check([q['rank'] for q in sorted(a[lo:hi],key=lambda t:-t['score'])]==list(range(1,hi-lo+1)),'Locked ranks')
        for r,t in zip(ds,a[:1050],strict=True):r.setdefault('arms',{})[tag]=t
    rows=batches('cf_{}.gz',run['files'])
    check(len(rows)==1000 and all(len(t['events'])==12 for t in rows),'Coverage')
    for i,r in enumerate(rows):
        check(r['id']==ds[i]['id'] and set(r['events'])==unique,'ID or event mismatch')
        check(len(r['before'])==(18 if i<800 else 3),'Baseline')
        for tag,t in r['events'].items():
            a=ds[i]['arms'][tag];z=t['change'][0]
            check(a['layers']==[z['layer']] and z['matrix']==('up' if a['up'] else 'down') and z['entries_changed']>0 and z['delta_l2']>0,'Executed edit')
            if i<800:check(len(t['after'])==18 and np.isfinite(t['after']).all(),'Paired margins')
            else:check(list(map(len,t['after']))==list(map(len,r['before'])),'Token coverage')
            if tag in unique:
                check(len(a['groups'])==32 and len(a['forecast'])==5 and all(0<=q<=1 for q in a['forecast']),'Missing group or forecast')
                check(z['inputs']==192*max(4,min(16,round(a['fine']*16))),'Sparse channels')
            check(a['raw_score']>=a['pre_score']-1e-5,'Revision monotonicity')
            if tag[0] in 'FG':check(len(a['generated'])==4 and all(0<=x<=1 for x in a['generated']),'Text forecast')
        for tag in alltags:
            r['events'][tag]=r['events'][canonical_tag(tag)]
    cf,zs=rows[:800],rows[800:]
    blind=read('blind.gz')
    check(sha(P/'blind.gz')==read('blind9.done')['digest'] and [r['id'] for r in blind]==[ds[i]['id'] for i in spec['blind_panel']],'Interventions')
    gen=batches('gen_{}.gz',read('language9.done')['files'])
    check([r['index'] for r in gen]==spec['generation']+list(range(1000,1050)),'Generation coverage')
    for r in gen:
        check(r['id']==ds[r['index']]['id'] and set(r['events'])=={tag1(k) for k in names},'Generation events')
        if r['index']<1000:
            for v,t in r['events'].items():check(t['change']==rows[r['index']]['events'][v]['change'],'Generation patch')
    mmlu=read('mmlu9.done')
    for i in spec['general']:
        part=read(f'mmlu_block_{i}.json')
        check(part['id']==i and set(part['after'])=={tag1(k) for k in names},'MMLU-Pro tags')
        check(part['before']==mmlu['before'] and part['after']==mmlu['events'][str(i)] and part['lock']==sha(P/'freeze9.done'),'MMLU block verification')
    # prepare() sorts the question list by token length. Verify the complete
    # registered set, then verify gold predictions against source IDs in that order.
    sys.path.insert(0,str(ROOT/'.cache/boolq-reader'))
    import duckdb
    db=duckdb.connect(':memory:',config={'threads':1})
    try:
        gold=dict(db.execute('SELECT question_id, answer_index FROM read_parquet(?)',[str(ROOT/'data/mmlu_pro_test.parquet')]).fetchall())
        check([gold[i] for i in mmlu['ids']]==mmlu['gold'],'MMLU gold order')
        categories=dict(db.execute('SELECT question_id, category FROM read_parquet(?)',[str(ROOT/'data/mmlu_pro_test.parquet')]).fetchall())
        counts_by_subject=Counter(categories[i] for i in mmlu['ids'])
        check(len(counts_by_subject)==14 and set(counts_by_subject.values())=={10},'MMLU-Pro balance')
        answers=[v[0] for v in db.execute('SELECT answer FROM read_parquet(?)',[str(ROOT/'data/boolq_validation.parquet')]).fetchall()]
    finally:db.close()
    check(sorted(mmlu['ids'])==sorted(spec['mmlu']) and len(set(mmlu['ids']))==140 and list(map(int,mmlu['events']))==spec['general'],'MMLU-Pro')
    check(sha(P/'boolq.gz')==read('fit91.done')['bool_hash'],'BoolQ evidence')
    b=read('boolq.gz')
    check([answers[i] for i in b['ids']]==b['gold'] and sorted(b['ids'])==list(range(3270)),'BoolQ labels')
    for v,p in b['scores'].items():check(((np.array(p)>=.5)==b['gold']).sum()==read('fit91.done')['retention']['right'][v],'BoolQ agreement')
    log=[json.loads(v) for v in (P/'monitor.jsonl').read_text().splitlines()]
    for r in gen:

        if r['index']<800:check(r['gold']==[ds[r['index']]['new']] and len(r['neighbors'])==2,'Generation labels')

    check(all(t['swap']==0 and t['peak']<=79 and t['writes']<=12*2**20 for t in log if 'end' in t),'Sensor limits')
    check(all(t['free'][0]>=7900 and t['free'][1]>=4800 and t['temp']<=69 for t in log if 'start' in t),'Launch headroom')
    check(all(len(q['after'])==4 and all(len(v)==140 for v in q['after'].values()) for q in [read(f'mmlu_block_{i}.json') for i in spec['general']]),'MMLU-Pro outputs')
    check(all(len(r['events'])==4 and all(len(v['text'])==len(r['prompts']) for v in r['events'].values()) for r in gen),'Open generation')
    check(len(read('replay9.done')['checks'])==240,'Replay coverage')
    followup=read('transfer_check9.done')
    check(followup['source']==sha(P/'evaluate9.done'),'Transfer evidence')
    observed={(t['index'],t['tag']) for t in followup['hits']}
    selected={(i+800,tag) for tag in alltags for i in np.flatnonzero(values(tag,z=True)[:,1])}
    check(selected==observed and len(observed)==len(followup['hits']),'Follow-up sample')
    for t in followup['hits']:
        check(t['exact'],'Independent zsRE replay')
        check(t['matched']==[starts(q,[t['target']]) for q in t['after'][:2]],'Generated answer check')
        check(ds[t['index']]['id']==t['id'] and ds[t['index']]['new']==t['target'],'Target')
    check([(t['tag'],t['id'],list(map(int,t['matched']))) for t in followup['hits']]==[('G2111',12407,[1,1])],'Transfer example')
    check(replay()==240,'Exact edit replay failed')
    check({t['end'] for t in log if 'end' in t and t['exit']==0}==set('register requests9 capture9 fit92 fit93 fit91 freeze9 blind9 evaluate9 replay9 baselines9 language9 mmlu9 transfer_check9'.split()),'Stage count')
    current=read('fit91.done')['retention']['right']
    check(all(current[tag1(k)]==current['N' if k in 'BG' else 'M'] for k in 'AEFG'),'BoolQ sharing')
    check(set(spec['cf']).isdisjoint(spec['train']+spec['validation']),'Split integrity')
    check(all(len(t['before'])==len(t['prompts']) and len(t['prompts'])==4 for t in gen),'Generation prompts')


    check(len(ds)==1050 and len(cf)==800 and len(zs)==200 and len(gen)==150,'Complete panel')
    check(all(r['cap']==5*2**30 and r['swapcap']==0 for r in log if 'start' in r),'Cgroup limits')
    for rec in log:
        for f,h in rec.get('code_hash',{}).items():check(sha(ROOT/f)==h,'Changed worker '+f)
    check(all(len(np.ravel(v['delta']))==12 for v in blind) and len(blind)==40,'Intervention count')
    check(all(len(t['trajectory'])==4 for i in spec['blind_panel'] for t in cf[i]['events'].values()),'Margin trajectory')
    check(all(sum(t['action']['mode']=='sparse' for t in r['trials'])==6 for r in dev),'Sparse supervision')
    check([t['index'] for t in gen]==read('language9.done')['indices'],'Recorded generation order')
    check(all(len(t['events'])==12 for t in val),'Validation coverage')
    check(set(mmlu['events'][str(spec['general'][0])])=={tag1(k) for k in names},'MMLU runs')

    check([(r['id'],r['before'][1]>0) for r in cf if r['before'][0]>0]==[(10840,True),(11429,True)],'Screening discrepancy')
    check([int(values(v)[:,1].sum()) for v in tags('F')+tags('G')]==[61,55,85,61,51,59],'Paper seed counts')
    examples={q['id']:q for q in gen[:100]}
    for k in 'AE':
        e=examples[15090]['events'][tag1(k)]
        check(e['text'][0].strip().split()==['Sega']*12 and e['change'][0]['layer']==23,'Repetition example')
    j=examples[4795]['index'];e=cf[j]['events'][tag1('F')]
    check(e['after'][1]==0 and event(cf[j]['before'],e['after'])[2]==1,'Tied rephrase')
    check(all(genhits(k)[4]==0 for k in names),'MQuAKE multi-hop check')
    verify_baselines()
    check({(t['index'],t['tag']) for t in read('replay9.done')['checks']}=={(i,t) for i in spec['replay'] for t in alltags},'Replay subjects')
    check(spec['seeds']==[2101,2107,2111] and list(names)==list('AEFG'),'Frozen arms')
    check(sum(t.get('writes',0) for t in log)<=48*2**20,'Write budget')
    check(len(set(spec['train']+spec['validation']+spec['cf']))==1280,'Subjects')
    # Independent reconstruction of the numerator directly from unaggregated rows.
    for v in alltags:
        direct=0
        for i,row in enumerate(cf):
            if ds[i]['arms'][v]['rank']>400:continue
            a=row['before'];b=row['events'][v]['after']
            direct+=int(a[1]<=0 and min(b[:2])>0 and all(a[j]<=0 or b[j]>0 for j in range(2,10)))
        check(direct==values(v)[:,1].sum(),'Direct count '+v)
    return True

def paired(v,scale=100):
    v=np.asarray(v,dtype=float)*scale
    rng=np.random.default_rng(820086)
    draws=[]
    for _ in range(100):
        indices=rng.integers(0,len(v),(200,len(v)))
        draws.append(v[indices].mean(1))
    return np.stack([v.mean(0),*np.quantile(np.concatenate(draws),[.025,.975],axis=0)],-1)

@lru_cache(None)
def values(tag,mode='selected',z=False):
    rows=[]
    for i,r in enumerate(zs if z else cf):
        a=ds[i+800 if z else i]['arms'][tag]
        take={'selected':a['rank']<=(100 if z else 400),'free':a['score']>lock['cuts'][tag]['cut'],'forced':True,'base':False}[mode]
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
    return paired(v,100/(.5 if mode=='selected' else 1))
def ci(q):
    return f'{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]'
def prediction(v):
    y=values(v,'forced')
    est=np.asarray([r['arms'][v]['forecast'] for r in ds[:800]])
    target=np.stack([y[:,1],y[:,2]],1)
    p=est[:,[4,2]]
    return [*[auroc(target[:,k],p[:,k]) for k in range(2)],*((p-target)**2).mean(0),*p.mean(0),*target.mean(0)]
def pred(k):
    return np.nanmean([prediction(v) for v in tags(k)],0)
def layers(k):
    return [a['arms'][v]['layers'][0] for v in tags(k) for a in ds[:800]]
def changes(k):
    controls=[a['arms'][v] for v in tags(k) for a in ds[:800]]
    edits=[r['events'][v]['change'][0] for v in tags(k) for j,r in enumerate(cf) if ds[j]['arms'][v]['rank']<=400]
    return [name(k),len(controls),sum(c['up'] for c in controls),layers(k).count(0),len(set(layers(k))),f"{mean(e['delta_l2'] for e in edits):.3f}",f"{mean(e['entries_changed'] for e in edits)/1e6:.2f}"]


def genhits(k):
    def answer(r):return r['events'][tag1(k)]['text'] if k else r['before']
    def hits(group,j):return sum(starts(answer(r)[j],r['gold']) for r in group)
    a,b=gen[:100],gen[100:]
    chain=[[starts(q,r['gold']) for q in answer(r)[1:]] for r in b]
    return [hits(a,0),hits(a,1),sum(starts(answer(r)[0],[ds[r['index']]['new']]) for r in b),sum(map(any,chain)),sum(map(sum,chain))]
def general(k):
    base=np.array(mmlu['gold'])==mmlu['before']
    after=np.array([r[tag1(k)] if k else mmlu['before'] for r in mmlu['events'].values()])==mmlu['gold']
    check(after.shape==(3,140),'Capability coverage')
    return [int(after.sum()),100*(after.mean()-base.mean()),int((base&~after).sum()),int((~base&after).sum()),int((base&~after).any(0).sum())]
def boolacc(k):
    return read('fit91.done')['retention']['right'][tag1(k) if k else 'base']
def replay():
    checks=read('replay9.done')['checks']
    check(len(checks)==240 and len({(t['index'],t['tag']) for t in checks})==240,'Replay count')
    return sum(all(t[k] for k in ['before','after','change']) for t in checks)

def rank(a):
    a=np.array(a).flatten()
    return (a[:,None]>a).sum(1)+.5*(a[:,None]==a).sum(1)
def corr(a,b):
    x=rank(a);y=rank(b)
    return np.corrcoef(x,y)[0,1] if x.std()*y.std()>0 else 0.
def rho(k):
    a=np.mean([[corr(p,np.abs(r['delta'])) for p,r in zip(forecasts['impact'][v],blind,strict=True)] for v in tags(k)],0)
    return [a.mean(),*np.quantile(np.random.default_rng(740081).choice(a,(5000,len(a))).mean(1),[.025,.975])]
def post(k):
    out=[]
    for v in tags(k):
        diff=np.array([np.subtract(cf[i]['events'][v]['trajectory'],cf[i]['initial']) for i in spec['blind_panel']])
        actual=np.sign(diff)*np.log1p(abs(diff))
        p=np.array(forecasts['post'][v])
        out.append([np.abs(p-actual).mean(),np.abs(actual).mean(),corr(p[:,-1],actual[:,-1])])
    return np.mean(out,0)

@lru_cache(None)
def open_array(k):
    rows=[]
    for r in gen[:100]:
        i=r['index']
        orig=r['before']
        text=r['events'][tag1(k)]['text'] if k else orig
        before=[starts(q,r['gold']) for q in orig[:2]]
        hit=[starts(q,r['gold']) for q in text[:2]]
        strict=int(values(tag1(k),'forced')[i,1]) if k else 0
        lost=sum(starts(a,[v]) and not starts(b,[v]) for a,b,v in zip(orig[2:],text[2:],r['neighbors'],strict=True))
        joint=int(strict and all(hit) and not all(before))
        selected=int(ds[i]['arms'][tag1(k)]['rank']<=400) if k else 0
        rows.append([strict,*hit,all(hit),joint,lost,selected,selected*joint])
    return np.array(rows,int)
def open_metrics(k):return open_array(k).sum(0)


methods=['FT','LoRA','rankOne','distributed']
labels={'A':'A   Earlier policy','E':'E   Calibrated','F':'F   Pretrained','G':'G   Random init.','FT':'Fine-tuning','LoRA':'LoRA','rankOne':'Rank-one','distributed':'Distributed'}
def verify_baselines():
    global basecases
    receipt=read('baselines9.done')
    check(receipt['methods']==methods and receipt['lock']==sha(P/'freeze9.done'),'Comparator receipt')
    basecases=batches('baseline_{}.gz',receipt['files'])
    check([r['index'] for r in basecases]==spec['comparison'] and len(set(spec['comparison']))==200,'Comparator panel')
    for r in basecases:
        src=cf[r['index']]
        check(src['id']==r['id'] and src['before']==r['before'] and list(r['events'])==methods,'Unpaired baseline')
        for k,t in r['events'].items():
            check(len(t['after'])==18 and np.isfinite(t['after']).all(),'Missing margins')
            check(t['fit_apply_seconds']>0 and [q['layer'] for q in t['change']]==([14,16,18] if k=='distributed' else [18]),'Method layers')
            check(all(q['delta_l2']>0 and q['entries_changed']>0 for q in t['change']),'Missing update')
            if k!='distributed':check(len(t['loss'])==(7 if k=='rankOne' else 6) and np.isfinite(t['loss']).all(),'Fit steps')
def matched(k):
    if k in names:return avg(k,'forced')[spec['comparison'],1:]
    return np.array([event(r['before'],r['events'][k]['after'] if k else r['before']) for r in basecases])
def magnitude(k):
    trials=[cf[i]['events'][t] for i in spec['comparison'] for t in tags(k)] if k in names else [r['events'][k] for r in basecases]
    return np.mean([[sum(q['delta_l2']**2 for q in t['change'])**.5,sum(q['entries_changed'] for q in t['change'])/1e6] for t in trials],0)
@lru_cache(None)
def comparator_gap(k):
    return paired(matched('F')[:,:2]-matched(k)[:,:2])
def cmp_table():
    rows=[]
    for k in ['',*names,*methods]:
        a=matched(k).mean(0)
        rows.append([labels[k] if k else 'Unedited',*[as_pct(a[i]) for i in (0,1,3,4,5,6)],*([f'{n:.2f}' for n in magnitude(k)] if k else ['0','0'])])
    return mdtable(['Method','Strict','Harm','Source','Rephrase','Nearby','CF+','Update L2','Entries (M)'],rows)
def power():
    import math
    from statistics import NormalDist
    p=spec['power']
    z=NormalDist().inv_cdf(1-p['alpha']/2)+NormalDist().inv_cdf(p['power'])
    return math.ceil((z*p['sd']/p['effect'])**2),z*p['sd']/p['n']**.5
def per(k):
    return total(k)[1:]/4
def verdict():
    d,l,u=gaps('F','G')[0]
    if l>0:return 'F cleared the registered superiority criterion on this panel.'
    if u<0:return 'The interval favors G on this panel.'
    return 'The interval includes zero. These data do not establish superiority or equivalence.'
def lead():
    d,l,u=gaps('F','G')[0]
    return f'With 400 edits allowed per 800 requests, the pretrained-head policy F achieved {per("F")[0]:.2f} strict successes per 100 edits. The random-initialized, trained control G achieved {per("G")[0]:.2f}. The paired difference was {d:+.2f} points (95% interval {l:+.2f} to {u:+.2f}). '+verdict()
def headline():
    return lead()+f' Both policies used the pretrained d1-Omni encoder. F harmed at least one nearby preference in {per("F")[1]:.2f} per 100 edits, compared with {per("G")[1]:.2f} for G.'
def conclusion():
    return headline()+f"\n\nThe three F minus G differences were 0.0, +1.0 and +6.5 points. Seed 2111 accounted for 26 of the 30 extra strict successes. A had the largest mean strict yield ({per('A')[0]:.2f} per 100). E had the fewest harmful edits ({per('E')[1]:.2f} per 100). These are descriptive findings.\n\nThe procedure produced temporary changes to real Qwen weights. The controller and a numerical executor jointly determined each edit. Of 100 forced generation cases, F achieved {open_metrics('F')[4]} new paired target prefixes with strict success. Its strict transfer count averaged {total('F',z=True)[1]:.2f} per 100 selected zsRE edits. These separate tests bound the claim we can make about useful answers. The experiment does not measure long-term retention, sequential editing, general intelligence, or an encoder-free control."
def seed_table():
    return mdtable(['Seed','F strict','G strict','F harmful','G harmful','Strict difference / 100'],[[s,*[int(values(k+str(s))[:,c].sum()) for c in [1,2] for k in 'FG'],f"{(values('F'+str(s))[:,1]-values('G'+str(s))[:,1]).sum()/4:+.2f}"] for s in seeds])
@lru_cache(None)
def rebuild():
    out=[]
    for j,s in enumerate(seeds):
        path=f'../milestone8/decisions_{s}.gz'
        check(sha(P/path)==read('../milestone8/freeze8.done')['digests'][j],'Prior policies')
        old=read(path);current=read(f'decisions_{s}.gz')
        check(read('../milestone8/protocol.json')['validation']==spec['validation'],'Shared validation')
        for k in names:
            tag=k+str(s)
            pairs=list(zip(old['actions'][tag][-100:],current['actions'][tag][-100:],strict=True))
            out.append([tag,sum(a['layers']==b['layers'] for a,b in pairs),sum(a==b for a,b in pairs),f"{mean(abs(a['score']-b['score']) for a,b in pairs):.3f}"])
    return out
def tab(n):
    if n==82:
        return mdtable(['Panel','Unique items','Evaluation'],[
          ['CounterFact','800','400 selected per seed and arm, all 800 measured'],
          ['Matched editors','200 of 800','All forced on identical subjects'],
          ['CounterFact generation','100 of 800','Source, hidden rephrase, two neighbors'],
          ['zsRE','200','100 selected per seed and arm'],
          ['MQuAKE','50','One rewrite and three multi-hop prompts each'],
          ['MMLU-Pro','140','10 per category, repeated on 3 edits'],
          ['BoolQ','3,270','Original d1 and two shared heads']])+'\n\n'+mdtable(['Seed','M drift','N drift','Feedback edits','Validation proposals','Test proposals'],[[s,*[f"{fits[j][k]['drift']:.6f}" for k in 'MN'],len(rewards[j])*2,400,4200] for j,s in enumerate(seeds)])
    if n==83:
        return '\n\n'.join(['**Selected edits on CounterFact** · Mean counts across three seeds. Preference percentages include skipped requests.',summary(),seed_table(),mdtable(['Paired difference per 100 edits','Strict (95% CI)','Harmful','Lost preferences'],[[a+' minus '+b,*map(ci,gaps(a,b))] for a,b in ['FG','FE','EA']]),'**Unedited Qwen**',summary('base',models='F').replace(name('F'),'Original'),'**Forced proposals**',summary('forced'),'**Validation cutoff**',summary('free'),mdtable(['Arm','Strict AUROC','Harm AUROC','Strict Brier','Harm Brier','Mean strict probability','Observed strict'],[[k,*[f'{x:.3f}' for x in pred(k)[:5]],f'{pred(k)[6]:.3f}'] for k in names])])
    if n==84:
        return cmp_table()+'\n\n'+mdtable(['F minus method, points','Strict (95% CI)','Harmful (95% CI)','Method median fit + apply (s)'],[[labels[k],*map(ci,comparator_gap(k)),f"{np.median([r['events'][k]['fit_apply_seconds'] for r in basecases]):.2f}"] for k in methods])
    if n==85:
        return '\n\n'.join(['**Selected edits on zsRE** · The last column reports the first hidden answer token.',summary(z=True),mdtable(['First seed','Strict / 100','Source','Hidden','Both','New joint','Neighbor losses','MQuAKE any / 50','MQuAKE hits / 150'],[[k or 'Original',*open_metrics(k)[:6],*genhits(k)[3:]] for k in ['',*names]]),mdtable(['First seed','MMLU-Pro right / 420','Change (pp)','Right to wrong','Wrong to right','Unique questions lost','BoolQ right / 3,270'],[[k or 'Original',general(k)[0],f'{general(k)[1]:+.2f}',*general(k)[2:],boolacc(k)] for k in ['',*names]]),mdtable(["Rebuild vs M8","Same layer / 100","Exact proposal records / 100","Mean absolute score change"],rebuild()),"**Reading the rebuild table** · Exact proposal records compare all saved proposal fields before calibration. A different numeric score counts as a difference. The final column is the mean absolute difference in raw score.",f"**Independent reload** · {replay()}/240 exact changes and scores. The one selected strict zsRE hit (G2111, case 12407) generated both target prefixes. The source continuation then repeated part of the name."])
    if n==86:
        return mdtable(['Policy','Proposals','Up matrix','Layer 0','Distinct layers','Mean update L2','Entries (M)'],[changes(k) for k in names])+'\n\n'+mdtable(['Record','SHA-256'],[[v,sha(P/v)] for v in ['protocol.json','freeze9.done','evaluate9.done','baselines9.done','replay9.done']])
    raise ValueError(n)

captions={82:'Planning sensitivity at 80% power using the prior paired variation.',83:'Strict success and neighborhood harm per 100 selected edits. Dots show seeds.',84:'Matched forced edits on 200 subjects. Every method received the same requests.',85:'Answers under forced generation and transfer under selected edits.',86:'Which Qwen layers received the selected edits?'}


def notes(n):
    if n==82:
        need,mde=power()
        return f"""**One confirmatory question.** Does initializing the decision head from d1-Omni improve the number of strict successes per 100 selected CounterFact edits? The 600M request encoder is pretrained in both arms. A reconstructs the earlier policy, E adds strength training and calibration, F adds answer supervision, and G repeats F with a trained random-initialized head.

**Power before testing.** The prior 400 subjects gave a paired standard deviation of {spec['power']['sd']:.2f} points after scaling to 100 selected edits. The normal approximation for a two-sided 5% test and 80% power gives {need} subjects for five points, or {mde:.2f} points at 800. This planning calculation assumes similar dispersion. A small effect can remain unresolved.

**Separation.** The training data include 400 earlier subjects and 20 reversed examples. Three-strength training reuses 480 measured edits on 160 training requests. Feedback runs anew for M and N. Forty validation subjects calibrate risks. A further 40 plus 20 reversed examples set optional score cutoffs. The 800 CounterFact subjects pass eligibility filters including initial rewrite failure. Ranks were locked before test edits. Sampling excludes known subject strings, not every alias or related entity."""
    if n==83:
        return headline()+"""\n\n**Strict success** requires a newly positive hidden paraphrase margin, a positive post-edit source margin and zero previously positive neighbors lost among eight. Harm means one or more losses. CF+ measures the preference on those neighbors with the edited statement prepended. It is reported separately.

**Batch check.** Cases 10840 and 11429 failed the individual source screen but favored the requested answer in the 18-prompt baseline batch. Both already favored the hidden rephrase there. Neither could count as a strict success. We retained both under the locked protocol.

**Uncertainty.** We average the three paired seed outcomes for each subject, keep skips unchanged, then resample 800 subjects together for 20,000 draws. The 95% percentile interval conditions on these seeds and fixed selections. Only F minus G strict success is confirmatory. Forced scores measure every proposal. The free cutoff is a separate policy that may abstain."""
    if n==84:
        return """All eight methods were forced to edit the same 200 presampled requests. Controllers average three seeds. Fine-tuning uses six normalized gradient steps at layer 18. LoRA fits a rank-four update for six steps. The rank-one editor fits a residual at layer 18 with two local guards. The distributed variant shares that residual over layers 14, 16 and 18 and recomputes the keys. These last two are local adaptations inspired by ROME and MEMIT. They omit the original global covariance estimation and mass-edit solve.

The distributed adaptation produced more strict successes than F (33.5% versus 19.0%) and more harmful edits (53.0% versus 23.2%). The two gradient baselines favored the target on every source and rephrase while losing an initially correct neighbor on 197 of 200 subjects. Those results apply to these settings only.

Every comparison uses the identical 18-prompt scoring batch. The comparator fit times include thermal holds and exclude scoring. The distributed timing includes the shared residual fit. Update L2 combines the actual BF16 deltas across affected matrices. These methods have different optimization costs, supervision and support sizes."""
    if n==85:
        return """The standard scorer reran 16 CounterFact and four zsRE subjects after a fresh load, across all 12 controller and seed combinations. We compared original scores, changed weights as measured by the saved delta summaries, edited scores and rollback. The evidence verifies sampled replay and offline analysis. Separately, the final table compares rebuilding the M8 recipes on the same 100 validation inputs before calibration. These training runs are not bitwise reproducible. Small numerical discrepancies in the first epoch and later differences in online feedback prevent treating a retrained controller as a saved checkpoint.

**Answer checks.** Greedy generation allows 12 new tokens. Prefix checks ignore case and require a word boundary. New joint means strict success plus both target prefixes together for the first time. The generated neighbor loss count spans 200 prompts. zsRE uses teacher-forced exact tokens for the source and previously incomplete rephrase with no lost correct locality tokens. The multi-hop test counts accepted answer prefixes on MQuAKE. These are local metrics on real datasets.

**Inspect the answer.** In case 15090, A and E changed layer 23. The source completion switched from “Adobe Systems, Inc.” to twelve repetitions of “Sega.” Both passed the prefix check. In case 4795, F changed layer 22. It generated the requested prefix on both prompts, but the hidden margin tied at zero and it lost one neighbor. No policy produced a multi-hop target on this MQuAKE subset.

**Retention checks.** MMLU-Pro repeats 140 questions under three separate edits per policy. BoolQ uses all validation items on the original and two adapted d1 heads shared across arms. These repeated observations cannot be treated as independent trials."""
    if n==86:
        return conclusion()+"""\n\nF's strict-success AUROC of 0.493 was near chance. Its strict yield was 16.75 per 100 selected edits and 17.58 per 100 forced proposals. This separates the ability to construct an effective update from the ability to predict which requests will work.

The controller ranks layers and predicts group scores, density, mixing and strength. A deterministic executor constructs a sparse rank-one update using the request and reference signals. The chart counts selected layers across all seeds. The table counts proposal layers across all 2,400 trials per arm and averages update size over the selected 1,200. Each intervention ended with rollback."""
    raise ValueError(n)

def plot(n):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import rc_context
    ink='#17354b';teal='#007d76';orange='#ad4a22';blue='#385f94';grid='#dce5ea'
    with rc_context({'font.size':11,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'axes.titleweight':'bold','font.family':'DejaVu Sans'}):
        f=Figure(figsize=(10,4.5 if n!=84 else 5.25),dpi=160,facecolor='white')
        FigureCanvasAgg(f)
        def style(ax,title):
            for edge in ax.spines.values():edge.set_visible(False)
            ax.grid(axis='x',color=grid);ax.set_axisbelow(True);ax.tick_params(length=0,pad=7)
            ax.set_title(title,loc='left',pad=15,fontsize=13)
        if n==82:
            a=f.subplots();f.subplots_adjust(left=.095,bottom=.17,right=.96,top=.84)
            style(a,'Minimum detectable difference per 100 selected edits')
            x=np.arange(200,1201)
            a.plot(x,power()[1]*np.sqrt(800/x),color=teal,lw=2.8)
            a.set_xlabel('Independent CounterFact subjects',labelpad=9)
            a.set_ylabel('Percentage points',labelpad=10)
            for p,c,desc in [(543,blue,'5-point design'),(800,orange,'Registered panel')]:
                y=power()[1]*np.sqrt(800/p)
                a.plot(p,y,'o',color=c,ms=8)
                a.vlines(p,3,y,linestyles='dotted',color=c)
                a.annotate(f'{desc}  ·  {p} subjects\n{y:.2f} points',(p,y),xytext=(9,17),textcoords='offset points',color=c,weight='bold')
            a.set_ylim(3,8.8)
        elif n==86:
            a=f.subplots();f.subplots_adjust(left=.17,bottom=.22,right=.97,top=.79)
            z=np.array([np.bincount([r['arms'][v]['layers'][0] for r in ds[:800] for v in tags(k) if r['arms'][v]['rank']<=400],minlength=24) for k in names])
            assert np.all(z.sum(1)==1200)
            a.imshow(z,aspect='auto',cmap='Blues',vmin=0,vmax=z.max())
            a.set_yticks(range(4),[labels[k] for k in names]);a.set_xticks(range(24));a.tick_params(length=0,pad=7)
            a.set_title('Selected edits by layer   /   1,200 per controller',loc='left',pad=18)
            a.set_xlabel('Qwen MLP layer (zero-based)     ·     Blank cells have no selections',labelpad=14)
            for (i,j),v in np.ndenumerate(z):
                if v:a.text(j,i,str(v),ha='center',va='center',fontsize=8.2,color='white' if v>.55*z.max() else ink)
            for edge in a.spines.values():edge.set_visible(False)
        else:
            ax=f.subplots(1,2);f.subplots_adjust(left=.18,right=.974,bottom=.14,top=.83,wspace=.23)
            ks=[*names,*methods] if n==84 else list(names)
            for j,a in enumerate(ax):
                style(a,(['Strict successes','Harmful edits'] if n!=85 else ['New joint answers  /  100','zsRE strict  /  100 selected'])[j])
                color=[teal,orange if n!=85 else blue][j]
                if n==83:raw=np.array([[values(v)[:,1+j].sum()/4 for v in tags(k)] for k in ks])
                elif n==84:raw=np.array([[100*matched(k)[:,j].mean()] for k in ks])
                else:raw=np.array([[open_metrics(k)[4] if j==0 else total(k,z=True)[1]] for k in ks])
                vals=raw.mean(1);limit=max(5,float(raw.max())*1.28)
                a.set_xlim(0,limit);a.set_ylim(len(ks)-.4,-.6)
                a.set_yticks(range(len(ks)),[labels[k] if not j else '' for k in ks])
                a.barh(range(len(ks)),vals,height=.53,color=color,alpha=.87)
                for i,v in enumerate(vals):
                    if n==83:a.scatter(raw[i],i+np.array([-.14,0,.14]),s=37,c=ink,edgecolors='white',zorder=5)
                    a.text(raw[i].max()+limit*.035,i,f'{v:.2f}' if n==83 else f'{v:.1f}',va='center',weight='bold',fontsize=10)
                if n==84:a.axhline(3.5,color=grid)
                if n!=85:a.set_xlabel('Per 100 '+('selected' if n==83 else 'forced')+' edits')
        out=io.BytesIO()
        f.savefig(out,format='png',dpi=160,metadata={'Software':'DWSP'})
        return out.getvalue()


def table(rows):
    q=[]
    for i,r in enumerate(rows):
        t='td' if i else 'th'
        q.append('<tr>'+''.join('<'+t+'>'+html.escape(str(x)) for x in r)+'</tr>')
    return '<table>'+''.join(q)+'</table>'
def traces():
    baseline_index={r['index']:j for j,r in enumerate(basecases)}
    hits=read('transfer_check9.done')['hits']
    lookup={r['index']:r for r in gen}
    for i,d in enumerate(ds[:1050]):
        bench='CounterFact' if i<800 else 'zsRE' if i<1000 else 'MQuAKE'
        subject=f"{i} · {d['id']} · {d['subject']} · {d['old']} → {d['new']}"
        parts=['<p><a href="runs/milestone9/freeze9.done">Calibration and lock</a> · Raw proposals · '+' · '.join(f'<a href="runs/milestone9/decisions_{j}.gz">{j}</a>' for j in seeds)+'']
        info=meta[i]
        parts.append(f' · <a href="runs/milestone9/trace_{480+i//20*20}.npz">Trace batch</a> · Offset {i%20} · First-token logit gap {info["actual"][0]-info["actual"][1]:+.2f} · Generated IDs {info["tokens"]}')
        if i<1000:
            parts.append(f' · <a href="runs/milestone9/cf_{i//5*5}.gz">Full raw outcome</a></p>')
            r=cf[i] if i<800 else zs[i-800]
            rows=[['Run','Rank','Free','Layer','Scale','Entries','Inputs','Prior layer','Hidden before → after','Lost','Strict','P(strict)','P(harm)','Uncertainty','P(both prefixes)']]
            for v in alltags:
                t=r['events'][v]
                arm=d['arms'][v]
                change=t['change'][0]
                b=t['after'];a=r['before']
                if i<800:
                    y=event(a,b);txt=f'{a[1]:+.2f} → {b[1]:+.2f}'
                else:
                    y=zmetric(a,b);txt=f'{mean(a[1]):.2f} → {mean(b[1]):.2f}'
                p=arm.get('forecast')
                rows.append([v,arm['rank'],'yes' if arm['score']>lock['cuts'][v]['cut'] else '–',change['matrix']+' '+str(change['layer']),f"{change['strength']:.3f}",f"{change['entries_changed']:,}",change.get('inputs','–'),arm.get('first_layer','–'),txt,y[2],y[0],as_pct(p[4]) if p else '–',as_pct(p[2]),as_pct(arm['uncertainty']),as_pct(arm['generated'][2]) if 'generated' in arm else '–'])
            parts.append('<pre>'+html.escape('\n'.join('  '.join(map(str,r)) for r in rows))+'</pre>')
        else:parts.append('</p>')
        if i in baseline_index:
            j=baseline_index[i];q=basecases[j]
            parts.append(f'<p>Matched editors · <a href="runs/milestone9/baseline_{j//5*5}.gz">Raw comparisons</a></p>')
            parts.append(table([['Method','Source before','After','Hidden before','After','Strict','Harm','Lost','Entries changed'],*[[k,round(q['before'][0],3),round(t['after'][0],3),round(q['before'][1],3),round(t['after'][1],3),*event(q['before'],t['after'])[:3],sum(a['entries_changed'] for a in t['change'])] for k,t in q['events'].items()]]))
        if i in lookup:
            q=lookup[i]
            parts.append('<p>Generated answers · first seed · all policies forced</p>')
            parts.append(table([['Prompt','Original',*names],*[[prompt,q['before'][j],*[q['events'][tag1(k)]['text'][j] for k in names]] for j,prompt in enumerate(q['prompts'])]]))
            parts.append('<p>Accepted answers · '+html.escape(', '.join(q['gold']))+'</p>')
            if i<800:parts.append('<p>Nearby targets · '+html.escape(', '.join(q['neighbors']))+'</p>')
            if i>=1000:
                parts.append('<p>First rewrite target · '+html.escape(d['new'])+'</p>')
                parts.append(table([['Run','Layer','Matrix','Scale','Changed entries'],*[[v,t['change'][0]['layer'],t['change'][0]['matrix'],round(t['change'][0]['strength'],3),t['change'][0]['entries_changed']] for v,t in q['events'].items()]]))
        for hit in hits:
            if hit['index']==i:
                parts.append('<p>Independent generation replay · '+hit['tag']+'</p>')
                parts.append(table([['Prompt','Original','Edited'],*zip(hit['prompts'],hit['before'],hit['after'],strict=True)]))
        yield bench,subject,''.join(parts)
def trace_html():
    return ''.join('<details><summary>'+html.escape(b+' · '+s)+'</summary><div style="overflow:auto">'+t+'</div></details>' for b,s,t in traces())



def resources():
    ends=[r for r in log if 'end' in r]
    breaks=sum(t['rests'] for t in ends);cool=sum(t['cool'] for t in ends);pace=sum(t['pace'] for t in ends)
    seconds=sum(t['seconds'] for t in ends)
    writes=sum(t['writes'] for t in ends)
    high=max(t['ram'] for t in ends)
    gpu=max(read(t['end']+'.done').get('peak',0) for t in ends if t['exit']==0)
    rows=[]
    for t in ends:
        rows.append([t['end'],t['exit'],t['seconds'],t['peak'],t['rests'],f"{t['ram']/2**20:.2f}",t['swap'],f"{t['writes']/2**20:.3f}"])
    diff=[(a,b) for r in cf[:4] for a,b in zip(r['reference'],r['before'][:10],strict=True)]
    return '\n\n'.join([
        f"**GPU execution** · {spec['preflight']['cuda']['name']}. The recorded stages took about {seconds/3600:.2f} hours including thermal rests, excluding gaps between jobs. There were {breaks} full thermal rests ({cool/60:.1f} minutes) and {pace/60:.1f} minutes of shorter pacing holds. The monitor reached {max(r['peak'] for r in ends)}°C. The guard uses 78°C as the pause trigger. A sampled peak can exceed that trigger before the worker fully stops. The largest reported PyTorch allocation was {gpu:,} MiB. This excludes driver and other processes.",
        f"**Memory** · The guard required a 5 GiB cgroup and zero swap allowance. The highest sampled cgroup peak was {high:,} bytes. The difference from the configured limit was {high-5*2**30:+,} bytes. Swap readings at stage ends were zero. RAM readings are cgroup high-water marks and can include earlier stages sharing the same scope.",
        f"**Storage** · Worker write counters sampled about {writes/2**20:.2f} MiB. They can miss final writes. They exclude publication of the notebook, report, guard logs and unrelated software. The guard checked a 12 MiB per-worker limit and prior stage totals before starting a new worker. No full model copies or optimizer states were saved.",
        "**Controls** · Workers required at least 7,900 MiB available host memory, 4,800 MiB free GPU memory and a launch temperature at or below 69°C. The guard paced work at 73°C and suspended at 78°C until 69°C. It was configured to stop on missing sensor data or an 80°C reading at the main check. Reference PyTorch kernels handled unavailable optional convolution and recurrent kernels.",
        f"**Pacing trial** · Seed 2107 used the original guard. Seed 2111 used shorter bursts with continuous thermal checks. Compare measured stage seconds and cooling holds below. Different seeds, ambient conditions and stage loads limit the interpretation. Worker algorithms and temperature thresholds were unchanged.",
        "**Temperature spot check** · A 100-second window observed 1,989 NVML readings and 500 nvidia-smi readings. Both read the same device sensor. NVML peaked at 79°C, nvidia-smi at 78.81°C. In a separate 130-second window, the three completely observed long worker stops took 0.50–2.26 seconds to reach 73°C and 10.01–15.99 seconds to reach the 69°C restart reading. The two partial stops were excluded. These observations describe those windows only. [Sample summaries](runs/milestone9/thermal_windows.json).",
        mdtable(['Stage','Exit','Seconds','Peak °C','Rests','RAM MiB','Swap bytes','Sampled MiB'],rows),
        "**Checkpoints** · The runner commits each completed stage, each of 53 trace blocks, 40 comparator blocks, 20 validation blocks, 200 test blocks, 30 text generation blocks and three MMLU-Pro panels. A completed training seed stores the decisions, feedback and learning curves. Stopping within a seed requires repeating that seed. Completed stages are skipped on resume. No permanent changes were made to Qwen’s weights.",
        f"**Scoring** · {sum(t['fast'] for t in cf)} of 800 CounterFact cases used the audited short path after matching the reference on the original and the first edit. Other cases used the reference. We checked baseline restoration after each case and replayed 20 subjects across four versions and three seeds in a separate process. All {replay()} sampled edits reproduced the recorded change and both scores.",
        f"**Batch sensitivity** · An extra baseline check on the first four cases used ten prompts without CF+ alongside the registered 18-prompt batches. The maximum absolute score difference on the shared prompts was {max(abs(a-b) for a,b in diff):.5f}. Exactly {sum((a>0)!=(b>0) for a,b in diff)} of {len(diff)} preferences changed sign. Reported comparisons consistently use the 18-prompt layout.",
        "**Evidence** · [Protocol](runs/milestone9/protocol.json) · [Decision lock](runs/milestone9/freeze9.done) · [Replay](runs/milestone9/replay9.done) · [Generation](runs/milestone9/language9.done) · [MMLU-Pro](runs/milestone9/mmlu9.done) · [zsRE follow-up](runs/milestone9/transfer_check9.done) · [Training pairs](runs/milestone8/dose8.done) · [Monitor](runs/milestone9/monitor.jsonl) · [Worker log](runs/milestone9/progress.log)",
        "The next cell preserves the Milestone 9 programs. Earlier modules and the training evidence remain in the project. Run \x60.venv/bin/python -B milestone9_results.py --check\x60 to verify the saved measurements offline."])
def validation():
    setup()
    return "Milestone 9 verified 13,800 proposals including validation, 1,200 validation edits, 12,000 CounterFact and zsRE trials, 800 matched comparator edits, 480 hidden interventions, 240 sampled replays, 150 generation cases, 1,680 edited MMLU-Pro responses and 3,270 distinct BoolQ labels."

def manifest():
    files=list(ROOT.glob('milestone9*.py'))+[p for p in P.rglob('*') if p.is_file()]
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
    def md(text):return new_markdown_cell(text,metadata=dict(dwsp_m9_kind='narrative'))
    def block(k,count):
        out=[new_output('display_data',data={m:t},metadata={}) for m,t in outputs(k)]
        return new_code_cell("from milestone9_results import present\npresent("+repr(k)+")",outputs=out,execution_count=count,metadata={'dwsp_m9_kind':str(k)})
    toc=' · '.join(f'[{n}](#phase-{n})' for n in titles)
    models=mdtable(['ID','Controller'],[[k,spec['versions'][k]] for k in names])
    cells=[md('<a id="m9-index"></a>\n## Milestone 9 results · Does decision-head pretraining improve weight editing?\n\n'+headline()+'\n\n'+models+'\n\n'+checks+'\n\n**Phases** '+toc+' · [Traces](#m9-traces) · [Run log](#m9-resources)')]
    for n in titles:
        cells.extend([md(f'<a id="phase-{n}"></a>\n## Phase {n} · {titles[n]}\n\n'+notes(n)+'\n\n[Milestone 9 index](#m9-index)'),block(n,n-81)])
    cells.extend([md("""<a id="m9-traces"></a>
## Decisions and observed changes

A rank of 400 or less on CounterFact or 100 or less on zsRE means the policy selected this case. Free shows the validation cutoff decision. The matched subset also shows the four conventional methods. The lock and raw proposals reproduce each ranking. Prior layer shows the initial choice when available. The archive keeps the exact executed controls. Every distinct proposal was measured independently. Hidden shows the rephrase preference margin on CounterFact and teacher-forced token accuracy on zsRE. Strict is a binary indicator."""),block('traces',6),md('<a id="m9-resources"></a>\n## Run log and programs'),block('resources',7)])
    code=''.join('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>' for p in sorted(ROOT.glob('milestone9*.py')))
    cells.append(new_code_cell("from pathlib import Path\nimport html\nfrom IPython.display import HTML, display\nfor p in sorted(Path('.').glob('milestone9*.py')):\n    display(HTML('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>'))",outputs=[new_output('display_data',data={'text/html':code})],execution_count=8,metadata={'dwsp_m9_kind':'programs','dwsp_inputs':manifest()}))
    cells.append(md('## Milestone 9 conclusion\n\n'+conclusion()+'\n\n[Milestone 9 index](#m9-index) · [Project contents](#contents)'))
    return cells
def verify_section(book):
    status=validation()
    cells=[c for c in book['cells'] if c['metadata'].get('dwsp_milestone')==9]
    blocks={c['metadata'].get('dwsp_m9_kind'):c for c in cells if c['cell_type']=='code'}
    check(len(cells)==18 and len(blocks)==8,'Unexpected section size')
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
        verify_section(mn.extended(mn.read(mn.MASTER),9,'milestone-09','Does decision-head pretraining improve weight editing?',cells))
        mn.append_section(9,'milestone-09','Does decision-head pretraining improve weight editing?',cells)
    if sys.argv[1:] in (['--append'],['--check']):
        print(verify_section(mn.read(mn.MASTER)))
    else:print(validation())
