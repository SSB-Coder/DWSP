"""Offline reconstruction and verification of Milestone 8, without model execution."""
import base64,gzip,html,io,json,sys
from functools import lru_cache
from pathlib import Path
from statistics import mean
from collections import Counter
import numpy as np
from milestone2_results import check,sha,auroc,mdtable,starts,as_pct
ROOT=Path(__file__).resolve().parent
P=ROOT/'runs/milestone8'
oldsha='e7bcc89881915f0665957820d7fe0bfa9b91f61e01c473c2fcea64f4b2d2fb37'
spec=json.loads((P/'protocol.json').read_text())
names=spec['versions']
seeds=spec['seeds']
import hashlib
from milestone8_calibration import canonical_tag, adjusted, calibrate, thresholds
titles={74:'What changed when only edit strength varied?',75:'Can d1 learn from generated answers?',76:'Did recalibration fix overconfidence?',77:'What changed inside Qwen?',78:'When did the controllers choose to skip?',79:'Seven controllers at equal coverage',80:'Did Qwen actually give the requested answer?',81:'Did other abilities survive the edit?'}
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
    check(len(set(spec['train']+spec['validation']+spec['cf']))==880,'CounterFact splits')
    check(sha(P/'requests.safetensors')==read('requests8.done')['hash'],'d1 requests')
    meta=[];dev=[]
    for key in ('capture8','develop6'):
        record=read(key+'.done' if key=='capture8' else '../milestone6/develop6.done')
        for j,digest in enumerate(record.get('files',record.get('hashes'))):
            p=P/(f'trace_{480+j*20}.npz' if key=='capture8' else f'../milestone6/dev_{j*20}.npz')
            check(sha(p)==digest,'Changed block '+str(p))
            with np.load(p) as z:
                check(z['fine'].shape[1:]==(24,32,4),'Channel traces')
                if key=='capture8':meta.extend(json.loads(gzip.decompress(z['meta'].tobytes())))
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
    check(sha(P/'../milestone7/freeze7.done')==spec['previous_lock'],'Prior lock')
    check(sha(P/'../milestone7/decisions_2101.gz')==read('../milestone7/freeze7.done')['digests'][0],'Parent proposals')
    parents={t['index']:t for t in read('../milestone7/decisions_2101.gz')['feedback']}
    info=read('dose8.done')
    dose=batches('dose_{}.gz',info['files'])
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
    check(len(subjects)==650,'Duplicate subjects')
    for phase in (3,4,5):
        check(subjects.isdisjoint(map(norm,read('../milestone%d/actions.gz'%phase)[:320])),'Earlier subjects')
    import milestone6_results as old
    check(subjects.isdisjoint(map(norm,old.dataset())),'Repeated M6 subject')
    import milestone7_results as last
    check(subjects.isdisjoint(map(norm,last.dataset())),'Repeated M7 subject')
    check(spec['previous_book']==oldsha,'Initial notebook')
    for phase in range(1,8):
        check(set(spec['mmlu']).isdisjoint(read('../milestone%d/protocol.json'%phase)['mmlu']),'MMLU-Pro overlap')
    check_training();dose_check()
    raw={}
    lock=read('freeze8.done')
    run=read('evaluate8.done')
    check(sha(P/'protocol.json')==lock['protocol'] and sha(P/'freeze8.done')==run['lock']==read('blind8.done')['commit'],'Broken lock')
    forecasts={'impact':{},'post':{}}
    fits=[];rewards=[]
    val=batches('validation_{}.gz',lock['files'])
    check(len(val)==100 and [v['id'] for v in val[:80]]==spec['validation'],'Validation subjects')
    for j,s in enumerate(seeds):
        name=f'decisions_{s}.gz'
        check(sha(P/name)==lock['digests'][j]==read(f'fit8{j+1}.done')['digest'],'Decision hash')
        run8=read(name)
        fits.append(run8['training']);rewards.append(run8['feedback'])
        check(set(fits[-1])==set('MNABEFG') and all(len(fits[-1][k]['loss'])==8 and fits[-1][k]['drift']>0 for k in 'MN'),'Training epochs or drift')
        check(all(len(fits[-1][k])==(16 if k in 'AB' else 12) and np.isfinite(fits[-1][k]).all() for k in 'ABEFG'),'Training history')
        check([r['index'] for r in rewards[-1]]==spec['online_panel'],'Feedback indices')
        for r in rewards[-1]:
            check(r['id']==spec['train'][r['index']] and set(r['events'])=={'M','N'},'Feedback overlap')
            for t in r['events'].values():verify_trial(r,t)
        check(set(run8['actions'])=={k+str(s) for k in 'ABEFG'},'Independent actions')
        raw.update(run8['actions'])
        for tag,t in run8['predictions'].items():
            for what in forecasts:forecasts[what][tag]=t[what]
    unique=set(raw)
    for tag in alltags:
        raw[tag]=raw[canonical_tag(tag)]
        for what in forecasts:forecasts[what][tag]=forecasts[what][canonical_tag(tag)]
    check(len(unique)==15 and len(raw)==21,'Policy coverage')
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
        check(len(a)==750,'Action count')
        for lo,hi in ((0,400),(400,600),(600,650)):
            check([q['rank'] for q in sorted(a[lo:hi],key=lambda t:-t['score'])]==list(range(1,hi-lo+1)),'Locked ranks')
        for r,t in zip(ds,a[:650],strict=True):r.setdefault('arms',{})[tag]=t
    rows=batches('cf_{}.gz',run['files'])
    check(len(rows)==600 and all(len(t['events'])==15 for t in rows),'Coverage')
    for i,r in enumerate(rows):
        check(r['id']==ds[i]['id'] and set(r['events'])==unique,'ID or event mismatch')
        check(len(r['before'])==(18 if i<400 else 3),'Baseline')
        for tag,t in r['events'].items():
            a=ds[i]['arms'][tag];z=t['change'][0]
            check(a['layers']==[z['layer']] and z['matrix']==('up' if a['up'] else 'down') and z['entries_changed']>0 and z['delta_l2']>0,'Executed edit')
            if i<400:check(len(t['after'])==18 and np.isfinite(t['after']).all(),'Paired margins')
            else:check(list(map(len,t['after']))==list(map(len,r['before'])),'Token coverage')
            if tag in unique:
                check(len(a['groups'])==32 and len(a['forecast'])==5 and all(0<=q<=1 for q in a['forecast']),'Missing group or forecast')
                check(z['inputs']==192*max(4,min(16,round(a['fine']*16))),'Sparse channels')
            check(a['raw_score']>=a['pre_score']-1e-5,'Revision monotonicity')
            if tag[0] in 'FG':check(len(a['generated'])==4 and all(0<=x<=1 for x in a['generated']),'Text forecast')
        for tag in alltags:
            r['events'][tag]=r['events'][canonical_tag(tag)]
    cf,zs=rows[:400],rows[400:]
    blind=read('blind.gz')
    check(sha(P/'blind.gz')==read('blind8.done')['digest'] and [r['id'] for r in blind]==[ds[i]['id'] for i in spec['blind_panel']],'Interventions')
    gen=batches('gen_{}.gz',read('language8.done')['files'])
    check([r['index'] for r in gen]==spec['generation']+list(range(600,650)),'Generation coverage')
    for r in gen:
        check(r['id']==ds[r['index']]['id'] and set(r['events'])=={tag1(k) for k in names},'Generation events')
        if r['index']<600:
            for v,t in r['events'].items():check(t['change']==rows[r['index']]['events'][v]['change'],'Generation patch')
    mmlu=read('mmlu8.done')
    for i in spec['general']:
        part=read(f'mmlu_block_{i}.json')
        check(part['id']==i and set(part['after'])=={tag1(k) for k in names},'MMLU-Pro tags')
        check(part['before']==mmlu['before'] and part['after']==mmlu['events'][str(i)] and part['lock']==sha(P/'freeze8.done'),'MMLU block verification')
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
    check(sha(P/'boolq.gz')==read('fit81.done')['bool_hash'],'BoolQ evidence')
    b=read('boolq.gz')
    check([answers[i] for i in b['ids']]==b['gold'] and sorted(b['ids'])==list(range(3270)),'BoolQ labels')
    for v,p in b['scores'].items():check(((np.array(p)>=.5)==b['gold']).sum()==read('fit81.done')['retention']['right'][v],'BoolQ agreement')
    log=[json.loads(v) for v in (P/'monitor.jsonl').read_text().splitlines()]
    for r in gen:
        check(all(r['events'][tag1(k)]==r['events'][tag1('A')] for k in 'CD'),'Generation reuse')
        if r['index']<400:check(r['gold']==[ds[r['index']]['new']] and len(r['neighbors'])==2,'Generation labels')
    check(all(part[tag1('A')]==part[tag1('C')]==part[tag1('D')] for part in mmlu['events'].values()),'MMLU shared edits')
    check(all(t['swap']==0 and t['peak']<=79 and t['writes']<=12*2**20 for t in log if 'end' in t),'Sensor limits')
    check(all(t['free'][0]>=7900 and t['free'][1]>=4800 and t['temp']<=69 for t in log if 'start' in t),'Launch headroom')
    check(all(len(q['after'])==7 and all(len(v)==140 for v in q['after'].values()) for q in [read(f'mmlu_block_{i}.json') for i in spec['general']]),'MMLU-Pro outputs')
    check(all(len(r['events'])==7 and all(len(v['text'])==len(r['prompts']) for v in r['events'].values()) for r in gen),'Open generation')
    check(len(read('replay8.done')['checks'])==42,'Replay coverage')
    followup=read('transfer_check8.done')
    check(followup['source']==sha(P/'evaluate8.done'),'Transfer evidence')
    observed={(t['index'],t['tag']) for t in followup['hits']}
    selected={(i+400,tag) for tag in alltags for i in np.flatnonzero(values(tag,z=True)[:,1])}
    check(selected==observed and len(observed)==len(followup['hits']),'Follow-up sample')
    for t in followup['hits']:
        check(t['exact'],'Independent zsRE replay')
        check(t['matched']==[starts(q,[t['target']]) for q in t['after'][:2]],'Generated answer check')
        check(ds[t['index']]['id']==t['id'] and ds[t['index']]['new']==t['target'],'Target')
    check(replay()==42,'Exact edit replay failed')
    check({t['end'] for t in log if 'end' in t and t['exit']==0}==set('register requests8 capture8 dose8 fit82 fit83 fit81 freeze8 blind8 evaluate8 replay8 language8 mmlu8 transfer_check8'.split()),'Stage count')
    current=read('fit81.done')['retention']['right']
    check(all(current[tag1(k)]==current['N' if k in 'BG' else 'M'] for k in 'ABCDEFG'),'BoolQ sharing')
    check(set(spec['cf']).isdisjoint(spec['train']+spec['validation']),'Split integrity')
    check(all(len(t['before'])==len(t['prompts']) and len(t['prompts'])==4 for t in gen),'Generation prompts')
    check(all(list(np.flatnonzero(open_array(k)[:,4]))==[next(j for j,q in enumerate(gen[:100]) if q['id']==15026)] for k in names),'Joint case identity')
    check(open_metrics('F')[-1]==0 and not selected and all(genhits(k)[3]==0 for k in names),'Transfer interpretation')
    check(len(ds)==650 and len(cf)==400 and len(zs)==200 and len(gen)==150,'Complete panel')
    check(all(r['cap']==5*2**30 and r['swapcap']==0 for r in log if 'start' in r),'Cgroup limits')
    for rec in log:
        for f,h in rec.get('code_hash',{}).items():check(sha(ROOT/f)==h,'Changed worker '+f)
    check(all(len(np.ravel(v['delta']))==12 for v in blind) and len(blind)==40,'Intervention count')
    check(all(len(t['trajectory'])==4 for i in spec['blind_panel'] for t in cf[i]['events'].values()),'Margin trajectory')
    check(all(sum(t['action']['mode']=='sparse' for t in r['trials'])==6 for r in dev),'Sparse supervision')
    check([t['index'] for t in gen]==read('language8.done')['indices'],'Recorded generation order')
    check(all(len(t['events'])==15 for t in val),'Validation coverage')
    check(set(mmlu['events'][str(spec['general'][0])])=={tag1(k) for k in names},'MMLU runs')
    check(set(spec['targets'])=={'strict','harm','lost','strict_auc','harm_auc','zs','causal_rho','final_rho','advantage','generated'},'Protocol targets')
    return True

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
    rng=np.random.default_rng(740081)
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
    a,b=gen[:100],gen[100:]
    chain=[[starts(q,r['gold']) for q in answer(r)[1:]] for r in b]
    return [hits(a,0),hits(a,1),sum(starts(answer(r)[0],[ds[r['index']]['new']]) for r in b),sum(map(any,chain)),sum(map(sum,chain))]
def general(k):
    base=np.array(mmlu['gold'])==mmlu['before']
    after=np.array([r[tag1(k)] if k else mmlu['before'] for r in mmlu['events'].values()])==mmlu['gold']
    check(after.shape==(3,140),'Capability coverage')
    return [int(after.sum()),100*(after.mean()-base.mean()),int((base&~after).sum()),int((~base&after).sum()),int((base&~after).any(0).sum())]
def boolacc(k):
    return read('fit81.done')['retention']['right'][tag1(k) if k else 'base']
def replay():
    checks=read('replay8.done')['checks']
    check(len(checks)==42 and len({(t['index'],t['tag']) for t in checks})==42,'Replay count')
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

def targets():
    s,h=total('F')[1:3]/2;z=total('F',z=True)[1]
    sa,ha=pred('F')[:2]
    gap=gaps('F','G')[0]
    lost=total('F')[3]/2;r=rho('F')[0]
    return [['Strict / 100','≥ 30',f'{s:.1f}',s>=30],['Harmful / 100','≤ 15',f'{h:.1f}',h<=15],
      ['Neighbors lost / 100','≤ 20',f'{lost:.1f}',lost<=20],
      ['Intervention rank correlation','≥ 0.70',f'{r:.3f}',r>=.7],
      ['Strict AUROC','≥ 0.80',f'{sa:.3f}',sa>=.80],['Harm AUROC','≥ 0.80',f'{ha:.3f}',ha>=.8],
      ['Final change rank','≥ 0.60',f'{post("F")[2]:.3f}',post('F')[2]>=.60],['zsRE strict / 100','≥ 20',f'{z:.1f}',z>=20],
      ['New strict + both generated / 100','≥ 10',str(int(open_metrics('F')[4])),open_metrics('F')[4]>=10],
      ['F minus G strict','95% lower bound > 0',ci(gap),gap[1]>0]]
def target_table():
    return mdtable(['F · primary version','Target','Measured','Result'],[[*t[:3],'Met' if t[-1] else 'Missed'] for t in targets()])


captions={
 74:'Outcomes of changing only the strength of each training edit, measured at three settings on the same 160 subjects.',
 75:'Loss during the shared base training and the subsequent paired training. Compare curves within each objective.',
 76:'Mean predicted and observed rates when all 400 proposals are applied, averaged across seeds.',
 77:'Distribution of proposed layers over 1,200 CounterFact proposals per controller.',
 78:'Edit and skip behavior on 400 CounterFact requests at the validation cutoff, averaged across seeds.',
 79:'Strict successes and harmful edits per 100 selected on CounterFact at 50% coverage. Dots are individual seeds.',
 80:'Greedy generated answers compared with pairwise preferences on the same 100 forced CounterFact edits.',
 81:'MQuAKE first-hop and multi-hop hits on 50 subjects and MMLU-Pro correctness flips after three edits.'}

def fmt(xs):return [f'{x:.1f}' for x in xs]
def ci3(row):return f'{row[0]:.3f} [{row[1]:.3f}, {row[2]:.3f}]'
def dose_stats():
    rows=[]
    for j in range(3):
        vals=[]
        for r in dose:
            t=r['trials'][j];m=t['hits'];pre=r['hits']
            vals.append([t['delta']['strength'],t['strict'],t['harm'],t['lost'],m[0],m[1],all(m[:2]),sum(x and not y for x,y in zip(pre[2:],m[2:],strict=True))])
        a=np.asarray(vals)
        rows.append([['Low','Middle','High'][j],f'{a[:,0].mean():.3f}',*map(int,a[:,1:].sum(0))])
    return rows

def contrast():
    return [sum(len({key(t) for t in r['trials']})>1 for r in dose) for key in
            [lambda t:t['strict'],lambda t:t['harm'],lambda t:t['lost'],lambda t:tuple(t['hits'][:2])]]

def group_loss(k):
    return np.asarray([f[k] for f in fits])
def feedback(k,j):
    return [sum(t['events'][k][metric] for t in rewards[j]) for metric in ('strict','harm','lost')]
def movement(k):
    sel=[t for v in tags(k) for r in ds[:400] for t in [r['arms'][v]] if t['rank']<=200]
    return [sum(a['first_layer']!=a['layers'][0] for a in sel)/len(sel),mean(a['raw_score']-a['pre_score'] for a in sel)]
def uncertainty(k):
    rows=[]
    for tag in tags(k):
        u=np.array([r['arms'][tag]['uncertainty'] for r in ds[:400]])
        order=np.argsort(u,kind='stable')
        y=values(tag,'forced')[:,1:3]
        rows.append([u.mean(),*y[order[:100]].mean(0),*y[order[-100:]].mean(0)])
    return np.mean(rows,0)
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
        selected=int(ds[i]['arms'][tag1(k)]['rank']<=200) if k else 0
        rows.append([strict,*hit,all(hit),joint,lost,selected,selected*joint])
    return np.array(rows,int)
def open_metrics(k):return open_array(k).sum(0)
def gen_ci(a,b):
    y=open_array(a)[:,4]-open_array(b)[:,4]
    if not np.any(y):return '0.0 · no discordant pairs'
    v=np.random.default_rng(740081).choice(y,(5000,len(y))).sum(1)
    return ci([y.sum(),*np.quantile(v,[.025,.975])])
def text_forecast(k):
    y=np.array([ds[q['index']]['arms'][tag1(k)]['generated'] for q in gen[:100]])
    target=open_array(k)[:,[1,2,3,5]]>0
    return [k,*[as_pct(t) for pair in zip(y.mean(0),target.mean(0)) for t in pair]]
def generation_examples():
    arr=open_array('F')
    picks=[]
    for condition,label in [(arr[:,4]==1,'Joint success'),((arr[:,0]==1)&(arr[:,4]==0),'Preference only'),(arr[:,5]>0,'Neighbor prefix lost'),(arr[:,0]==0,'No strict success')]:
        ids=[j for j in np.flatnonzero(condition) if all(i!=j for i,_ in picks)]
        if ids:picks.append((ids[0],label))
    rows=[]
    for j,label in picks:
        q=gen[j];d=ds[q['index']]
        cut=lambda s:html.escape(' '.join(s.split())[:58]).replace('*','&#42;')
        positions=[0,1]
        if label=='Neighbor prefix lost':
            positions=[p for p in [2,3] if starts(q['before'][p],[q['neighbors'][p-2]]) and not starts(q['events'][tag1('F')]['text'][p],[q['neighbors'][p-2]])]
        for pos in positions:
            rows.append([label if pos!=1 else 'Rephrase',q['id'],cut(d['subject'] if pos<2 else q['prompts'][pos]),cut(d['new'] if pos<2 else q['neighbors'][pos-2]),cut(q['before'][pos]),cut(q['events'][tag1('F')]['text'][pos])])
    return mdtable(['Example','Case','Subject or neighbor prompt','Target','Original','Edited'],rows)

def weight_row(k):
    edits=[r['events'][v]['change'][0] for v in tags(k) for j,r in enumerate(cf) if ds[j]['arms'][v]['rank']<=200]
    return [k,*changes(k)[1:5],*[f"{mean(t[key] for t in edits):.3f}" for key in ['strength','delta_l2']],as_pct(mean(t['relative_l2'] for t in edits)),changes(k)[-1]]

def seed_counts(k,z=False):
    return np.asarray([values(t,z=z)[:,1:4].sum(0)/(1 if z else 2) for t in tags(k)])
def before_after(z):
    q=[]
    for k in ['',*names]:
        a=avg(k or 'C','selected' if k else 'base',z)
        q.append([k or 'Before',*fmt(a[:,:4].sum(0)),*[as_pct(x) for x in a[:,4:].mean(0)]])
    return mdtable(['Version','Edits','Strict','Harmful','Lost','Source','Rephrase','Locality' if z else 'Nearby','First token' if z else 'CF+'],q)


def tab(n):
    join='\n\n'.join
    if n==74:
        return join([mdtable(['Setting','Mean scale','Strict','Harmful','Lost facts','Source prefix','Rephrase prefix','Both prefixes','Lost prefixes'],dose_stats()),
            '**Training subjects where changing the strength changed the outcome**',
            mdtable(['Outcome','Subjects out of 160'],list(zip(['Strict success','Harmful edit','Number of facts lost','Generated source or rephrase match'],contrast())))])
    if n==75:
        return join([mdtable(['Base head','Seed','Drift','Feedback cases','Strict','Harmful','Lost'],[[k,s,f"{fits[j][k]['drift']:.3f}",len(rewards[j]),*feedback(k,j)] for k in 'MN' for j,s in enumerate(seeds)]),
            mdtable(['Training stage','Seed','Epochs','Initial loss','Final loss'],[[k,s,len(group_loss(k)[j]),f'{group_loss(k)[j,0]:.4f}',f'{group_loss(k)[j,-1]:.4f}'] for k in 'ABEFG' for j,s in enumerate(seeds)])])
    if n==76:
        return join([mdtable(['Version','Strict AUC','Harm AUC','Strict Brier','Harm Brier','Strict forecast','Strict actual','Harm forecast','Harm actual'],[[k,*[f'{x:.3f}' for x in pred(k)[:4]],*[as_pct(pred(k)[j]) for j in [4,6,5,7]]] for k in names]),
            '**Average uncertainty and outcomes by uncertainty quartile**',
            mdtable(['Version','Mean uncertainty','Strict low','Harm low','Strict high','Harm high'],[[k,*[as_pct(q) for q in uncertainty(k)]] for k in names]),
            '**Logistic intercept and slope, by seed**',
            mdtable(['Version','Seed','Strict','Harm','Lost fraction'],[[k,s,*[' / '.join(f'{v:.3f}' for v in lock['calibration'][k+str(s)].get(str(col),[])) or 'Unchanged' for col in [4,2,3]]] for k in 'CDEFG' for s in seeds])])
    if n==77:
        return join([mdtable(['Version','Proposals','Up','Layer 0','Layers used','Scale','Change L2','Relative L2','Entries (M)'],[weight_row(k) for k in names]),
            mdtable(['Version','Revised layer','Score gain','Intervention rank (95% CI)','Change MAE','Zero-change MAE','Final rank'],[[k,as_pct(movement(k)[0]),f'{movement(k)[1]:.3f}',ci3(rho(k)),*[f'{x:.3f}' for x in post(k)]] for k in names])])
    if n==78:
        return join([mdtable(['Version','Cutoffs in seed order','Clean edits / 20','CF edits','Skipped','Strict','Harmful','Lost'],[[k,' / '.join(f"{lock['cuts'][t]['cut']:.3f}" for t in tags(k)),*fmt([mean(lock['cuts'][t]['clean_edits'] for t in tags(k)),total(k,'free')[0],400-total(k,'free')[0],*total(k,'free')[1:]])] for k in names]),
            '**zsRE at the same cutoffs, out of 200**',summary('free',True)])
    if n==79:
        return join([mdtable(['Version','CF strict / 100','CF harmful / 100','CF lost / 100','zsRE strict / 100','zsRE harmful / 100','zsRE lost / 100'],[[name(k),*fmt(total(k)[1:]/2),*fmt(total(k,z=True)[1:])] for k in names]),
            '**CounterFact across all 400 subjects, including skips**',before_after(False),
            '**zsRE across all 200 subjects, including skips**',before_after(True),
            '**Per-seed CounterFact counts out of 200 edits**',mdtable(['Version','Seed','Strict','Harmful','Lost'],[[k,t[1:],*map(int,values(t)[:,1:4].sum(0))] for k in names for t in tags(k)]),
            '**Paired differences per 100 selected, with 95% intervals**',
            mdtable(['Comparison','Strict','Harmful','Lost'],[[a+' minus '+b,*map(ci,gaps(a,b))] for a,b in ('FG','FE','FA','EA','CA','DA','AB')])])
    if n==80:
        return join([mdtable(['Version','Strict','Source','Rephrase','Both','New joint','Neighbor losses','Selected','Selected joint'],[[k or 'Before',*open_metrics(k)] for k in ['',*names]]),
            '**Generated-answer predictions and observed frequencies**',
            mdtable(['Version','Source forecast','Actual','Rephrase forecast','Actual','Both forecast','Actual','Any loss forecast','Actual'],[text_forecast(k) for k in 'FG']),
            '**Difference in new joint successes per 100 forced edits, with paired 95% intervals where estimable**',
            mdtable(['Comparison','Difference'],[[a+' minus '+b,gen_ci(a,b)] for a,b in ('FE','FG','FA')]),
            '**First recorded example in each available category for F**',generation_examples()])
    if n==81:
        extra=[]
        for t in read('transfer_check8.done')['hits']:
            for prompt,b,a in zip(t['prompts'],t['before'],t['after'],strict=True):
                clean=lambda s:html.escape(' '.join(s.split()))
                extra.append([t['id'],t['tag'],clean(t['target']),clean(prompt),clean(b),clean(a)])
        return join([mdtable(['Version','MQ first','MQ any','MQ total','MMLU right','Lost','Gained','Δ pp','BoolQ right'],[[k or 'Before',*genhits(k)[2:],general(k)[0],*general(k)[2:4],f'{general(k)[1]:+.2f}',boolacc(k)] for k in ['',*names]]),
          '**MMLU-Pro counts per edit, 140 questions per column**',
          mdtable(['Version',*[str(ds[i]['id']) for i in spec['general']]],[[k or 'Before',*[int(np.sum(np.array(part[tag1(k)] if k else mmlu['before'])==mmlu['gold'])) for part in mmlu['events'].values()]] for k in ['',*names]]),
          '**Open generation on every selected strict zsRE hit**',mdtable(['ID','Run','Edit target','Prompt','Before','After'],extra) if extra else 'No selected hits.',
          '**Registered targets**',target_table()])
    raise ValueError(n)

def plot(n):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    blue,red,ink,gray,accent='#08776e','#bc4b32','#142f46','#b3c5d2','#5266aa'
    labels=list(names)
    def frame(ax,title,rows):
        ax.set_title(title,loc='left',pad=14,fontsize=12,fontweight='bold')
        ax.set_yticks(range(len(rows)),rows)
        ax.set_ylim(len(rows)-.45,-.55)
        ax.grid(axis='x',color='#e1e8ee',lw=.7)
        ax.tick_params(length=0,pad=7)
        ax.set_axisbelow(True)
    def bars(ax,rows,x,title,color,fmt='.1f',lim=None):
        frame(ax,title,rows)
        ax.set_xlim(0,lim or max(max(x)*1.21,.5))
        bars=ax.barh(range(len(rows)),x,height=.52,color=color)
        if n!=79:ax.bar_label(bars,labels=[format(i,fmt) for i in x],padding=5,color=ink,fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
    def head(st,sub):
        fig.text(.05,.923,st,size=17,color=ink,weight='bold')
        fig.text(.05,.862,sub,size=10,color='#425970')
    def key(ax,legend,colors):
        ax.legend([Line2D([],[],color=c,marker='o',ms=7,lw=0) for c in colors],legend,loc='upper left',ncols=len(legend),frameon=False,bbox_to_anchor=(0,-.10),borderaxespad=0,fontsize=9)
    with mpl.rc_context({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':ink,'xtick.color':'#425970','ytick.color':ink}):
        fig=Figure(figsize=(11,5.6),dpi=110,facecolor='white')
        FigureCanvasAgg(fig)
        fig.subplots_adjust(top=.735,left=.09,right=.96,bottom=.15,wspace=.29)
        if n==74:
            head('Effect of edit strength on the training set','160 CounterFact subjects   /   Each subject retains the same layer and channel mask across all three edits')
            fig.subplots_adjust(left=.11,right=.96,wspace=.40)
            for ax,i,title,c in zip(fig.subplots(1,3),[2,3,7],['Strict success','Harmful edits','Both prefixes'],[blue,red,accent]):
                y=[r[i] for r in dose_stats()]
                bars(ax,['Low','Middle','High'],y,title,c,'.0f',max(5,max(y)*1.24))
            fig.text(.11,.06,'Counts use the same 160 subjects at each strength. Horizontal scales differ.',fontsize=9)
        elif n==77:
            head('Where each controller applied the edit','CounterFact   /   Share of proposals per layer (%)   /   Rows sum to 100% before rounding')
            a=fig.subplots()
            m=np.asarray([100*np.bincount(layers(k),minlength=24)/len(layers(k)) for k in names])
            cmap=mpl.colors.LinearSegmentedColormap.from_list('teal',['#f1f6fa','#31958c','#104758'])
            a.imshow(m,vmin=0,vmax=40,cmap=cmap,aspect='auto')
            a.set_xticks(range(24));a.set_yticks(range(7),labels)
            a.set_xlabel('Qwen decoder layer   ·   Labels show shares of at least 1%. Color saturates at 40%.',labelpad=15)
            a.tick_params(length=0,pad=8)
            for (i,j),v in np.ndenumerate(m):
                if v>=1:a.text(j,i,f'{v:.0f}',color='white' if v>=18 else ink,ha='center',va='center',size=9)
        elif n==76:
            head('Do forecasts match measured outcomes?','All 400 CounterFact proposals per seed (%)   /   Three seeds   /   Lower gaps are better')
            for j,a in enumerate(fig.subplots(1,2)):
                frame(a,['Strict successes','Harmful edits'][j],list(names))
                for i,k in enumerate(names):
                    x,y=100*pred(k)[[4+j,6+j]]
                    a.plot([x,y],[i,i],color=gray,lw=2)
                    a.scatter([x,y],[i,i],c=[accent,[blue,red][j]],s=65,zorder=3)
                a.set_xlim(0,max(35,max(110*pred(k)[4+j] for k in names)))
                key(a,['Forecast','Observed'],[accent,[blue,red][j]])
        elif n==75:
            head('How training changed the loss','Each thin line is a seed. The bold lines show means. Loss functions differ across panels.')
            for a,group,title in zip(fig.subplots(1,3),['AB','E','FG'],['Base outcomes','Paired strengths','With generation']):
                a.set_title(title,loc='left',pad=14,fontsize=12,weight='bold')
                for k in group:
                    c={'A':blue,'B':red,'E':accent,'F':blue,'G':red}[k]
                    y=group_loss(k)
                    x=np.arange(1,y.shape[1]+1)
                    a.plot(x,y.T,lw=1,color=c,alpha=.28)
                    a.plot(x,y.mean(0),lw=2.7,color=c,label=k)
                a.set_xticks([1,4,8,12]+([16] if len(x)==16 else []))
                a.set_xlabel('Epoch',labelpad=8)
                a.grid(axis='y',color='#e1e8ee')
                a.legend(frameon=False)
        elif n==78:
            head('The validation cutoff changes how often each model acts','CounterFact   /   Counts out of 400 requests per seed   /   Skipped requests are unchanged')
            a=fig.subplots()
            frame(a,'Executed edits',labels)
            y=np.arange(7);t=np.asarray([total(k,'free') for k in names])
            x=t[:,0]-t[:,1]-t[:,2]
            for v,c,l in zip([t[:,1],t[:,2],x],[blue,red,gray],[0,t[:,1],t[:,1]+t[:,2]]):a.barh(y,v,left=l,height=.59,color=c)
            for i,v in enumerate(t[:,0]):a.text(v+4,i,f'{v:.1f}',va='center',size=9)
            a.set_xlim(0,435)
            key(a,['Strict','Harmful','Other executed edits'],[blue,red,gray])
        elif n==79:
            head('CounterFact results at the same editing budget','Per 100 selected edits   /   Bars show the mean. Dots show all three training seeds.')
            for j,a in enumerate(fig.subplots(1,2)):
                bars(a,labels,[total(k)[j+1]/2 for k in names],['Strict successes   ·   Higher is better','Harmful edits   ·   Lower is better'][j],['#93cfc7','#f2b19d'][j],lim=49)
                for i,k in enumerate(names):
                    x=seed_counts(k)[:,j]
                    a.text(48,i,f'{x.mean():.1f}',ha='right',size=10,weight='bold',va='center')
                    a.scatter(x,i+np.arange(len(x))*.14-(len(x)-1)*.07,s=24,c=ink,edgecolors='white',linewidths=.5,zorder=3)
                a.set_xticks([0,10,20,30])
                a.axvline([30,15][j],color=ink,ls='--',lw=1)
            fig.text(.09,.04,'Dashed lines mark the registered targets for F.',color=ink,fontsize=9)
        elif n==80:
            head('Preference and generated answers on the same edits','100 CounterFact cases   /   Seed 2101   /   Forced edits   /   A, C and D share proposals')
            fig.subplots_adjust(left=.08,wspace=.28)
            for a,i,title,c in zip(fig.subplots(1,3),[0,3,4],['Strict preference','Both prefixes','New joint success'],[blue,accent,ink]):
                vals=[open_metrics(k)[i] for k in names]
                bars(a,labels,vals,title,c,'.0f',max(max(vals)*1.25,12))
                if i==4:a.axvline(10,ls='--',lw=1,color=red)
            fig.text(.08,.035,'The dashed line marks the target of ten new joint successes. Each panel uses its own horizontal scale.',fontsize=9)
        elif n==81:
            head('Generalization and knowledge retention','50 MQuAKE cases   /   Three separate CounterFact edits on the same 140 MMLU-Pro questions   /   Seed 2101')
            fig.subplots_adjust(left=.105,wspace=.38)
            axes=fig.subplots(1,3)
            rows=['Before',*names];runs=['',*names]
            for j,a in enumerate(axes[:2]):
                v=[genhits(k)[2+j] for k in runs]
                bars(a,rows,v,['First hop  /  50','Any multi-hop  /  50'][j],[blue,accent][j],'.0f',lim=max(5,max(v)+2))
            a=axes[2];frame(a,'MMLU-Pro  /  420',rows)
            for j,c in enumerate([red,blue]):
                a.barh(np.arange(8)+(-.17 if j==0 else .17),[general(k)[2+j] for k in runs],height=.32,color=c)
            key(a,['Lost','Gained'],[red,blue])
            a.xaxis.set_major_locator(MaxNLocator(4,integer=True))
        buf=io.BytesIO()
        fig.savefig(buf,format='png',metadata={'Software':'DWSP'})
        fig.clear()
        return buf.getvalue()



def lead():
    return (f"The revised d1 controller achieved {total('F')[1]/2:.1f} strict successes per 100 selected edits. Its matched control achieved {total('G')[1]/2:.1f}. "
            f"Recalibration reduced the error in average forecasts. It did not reliably identify which requests would succeed.")
def headline():
    return lead()+"\n\n"+(f"F minus G was {ci(gaps('F','G')[0])} strict successes per 100 selected (paired 95% interval). "
            f"F met {sum(t[-1] for t in targets())} of ten registered goals. Of 100 forced edits, only {open_metrics('F')[4]} passed the strict preference test and newly produced the requested prefix on both prompts. "
            "These temporary edits evaluated requested fact substitutions in Qwen3.5-2B-Base. They do not establish an improvement in general factual accuracy.")
def conclusion():
    a,c,e,f,g=[total(k)/2 for k in 'ACEFG']
    return (f"**Calibration improved probability estimates more than edit selection.** C and A applied identical weight changes. Across all proposals, success calibration moved the mean predicted success from {as_pct(pred('A')[4])} to {as_pct(pred('C')[4])}, against {as_pct(pred('A')[6])} observed. "
            f"Their success AUROC remained {pred('A')[0]:.3f}. D changed predicted harm from {as_pct(pred('A')[5])} to {as_pct(pred('D')[5])}, against {as_pct(pred('A')[7])} observed. These changes did not fix the ranking of individual edits.\n\n"
            f"**The primary comparison was inconclusive.** F had {f[1]:.1f} strict successes and {f[2]:.1f} harmful edits per 100 selected. G had {g[1]:.1f} and {g[2]:.1f}. "
            f"With the same pretrained base and no text supervision, E had {e[1]:.1f} strict successes and {e[2]:.1f} harmful edits. The additional generation objective did not improve the selected strict success rate on this panel. "
            f"Each of the seven versions achieved just one joint success on the same 100 generation cases. F would have skipped that case.\n\n"
            f"**Paired strength training with calibration reduced measured harm relative to A.** E made {e[2]:.1f} harmful edits per 100 selected, compared with {a[2]:.1f} for A. The exploratory paired difference was {ci(gaps('E','A')[1])}. Adding text supervision in F changed harm by {ci(gaps('F','E')[1])} per 100 relative to E. Neither result was the primary test. E combined multiple changes, so this comparison cannot isolate which one helped. B, the rebuilt Milestone 7 control, had the highest observed strict rate at {total('B')[1]/2:.1f} per 100. It was outside the primary comparison.\n\n"
            f"**Transfer.** No version achieved a strict selected zsRE success or a multi-hop target prefix on MQuAKE. On MMLU-Pro, F changed the aggregate accuracy by {general('F')[1]:+.2f} percentage points on the repeated 140-question panel. The pretrained head answered {boolacc('F'):,} of 3,270 BoolQ questions correctly compared with {boolacc('G'):,} for the trained control and {boolacc(''):,} before adaptation.\n\n**Limits.** The evidence covers three seeds and one target model. The random-initialized control still uses the pretrained d1 encoder. Calibration used 40 validation subjects per run. Greedy answers and capability checks used one seed. Each weight change was temporary and isolated. Cross-model effects and accumulated damage remain open questions.")


def notes(n):
    if n==74:
        return ("We selected 160 training subjects from the earlier feedback panel without using test performance. For each subject we replayed a single sparse proposal from the first Milestone 7 seed, alternating between the two parent heads. Only its strength control changed, from −1.1 through 0 to +1.1. The actual update scale depends on the layer norm. Qwen’s original weights were restored after each trial.\n\n"
                "Each strength has 160 observations. Strict success requires the requested answer to beat the original on the source and a newly corrected rephrase with no lost preferences among eight neighboring facts. The prefix columns count actual 12-token greedy completions starting with the target. Two of those eight neighbors were also generated. The training records preserve prompts, completions, exact controls, weight changes, before-and-after scores and internal gaps at four layers.\n\n"
                f"Going from middle to high increased source prefix matches from {dose_stats()[1][5]} to {dose_stats()[2][5]}. Strict successes stayed at {dose_stats()[1][2]} and harmful edits rose from {dose_stats()[1][3]} to {dose_stats()[2][3]}. These paired examples were used only in training.")
    if n==75:
        return ("We froze the d1-Omni-600M request encoder. For each seed we adapted a pretrained head M and a matched head N that started with random weights. Both used the same Qwen traces, graph inputs, eight supervised epochs and feedback from 256 training requests each. The original training pool contained 400 requests and 20 clean reversals. Head drift is the L2 change of the tracked head parameters.\n\n"
                "A and B rebuild the two Milestone 7 revision controllers. A 16-epoch outcome model uses 768 earlier sparse trials and 512 feedback edits per seed. E, F and G continue for 12 epochs on the 480 strength trials. They compare the consequences of different strengths within a request. F and G additionally learn source, rephrase, joint prefix and nearby prefix loss from generated answers. E omits this extra supervision. G uses the trained random-initialized head. The base controller and an auxiliary outcome network jointly score the edits.\n\n"
                "C and D use A’s proposals unchanged. Each separate controller can take two additional gradient steps on predicted utility, accepting only increases. Execution uses the selected layer, continuous controls and group scores. No hidden test feedback entered revision. Look at the held-out comparisons to assess generalization. Loss values from different objectives are on different scales.")
    if n==76:
        return ("The first 40 validation subjects fitted a separate regularized logistic correction for each applicable policy and seed. C recalibrates strict success. D recalibrates harm and the expected fraction of neighbors lost. E, F and G recalibrate all three. Corrections adjust rankings after proposal generation. They cannot repair an individual weight change. A, C and D therefore have identical outcomes when every edit is forced.\n\n"
                "The first table compares predicted and observed frequencies on all 400 CounterFact proposals per seed. AUROC measures ranking, with 0.5 indicating chance. A smaller Brier score indicates less squared probability error. A monotone calibration can reduce error while leaving AUROC unchanged.\n\n"
                "Uncertainty here is a proxy based on predicted Bernoulli variance. It is twice the sum of the strict and harm variances. E, F and G subtract 0.12 times this value from their score. Each quartile contains 100 cases per seed. An overconfident model can still assign a low uncertainty score to a poor edit.")
    if n==77:
        return ("The 24 Qwen layers each have 32 channel groups. The learned controls determine the layer, select 4–16 groups of 192 inputs each and set the magnitude and mixing coefficients. A fixed executor constructs the rank-one update from activations and gradients and writes it to a down projection. Every edit was reversed. This design still constrains the matrices and update family available to d1.\n\n"
                "Proposal counts pool all three seeds. Up counts up-projection edits. Scale, measured L2 change, change relative to the original matrix and changed entries in millions are averages over selected edits. Revised layer is the fraction of selections that switched layer during revision. Score gain measures change before calibration.\n\n"
                "On a 40-subject subset of the held-out panel, 12 hidden interventions per subject measured the effect of disturbing internal activations. Effect rank is the mean within-subject Spearman correlation with absolute measured effects, with a subject bootstrap interval. We also measured changes to the target versus foil gap at layers 5, 11, 17 and 23. Errors use signed log-transformed changes. Final rank compares predictions with actual changes at layer 23.")
    if n==78:
        return ("For each run we chose the score cutoff using the remaining 40 validation requests and 20 clean reversals. Each strict success earned 2 points. A harmful edit cost 1.35 points, a lost neighbor cost 0.255 and any edit cost 0.06. Ties favored fewer edits. The same cutoff was then applied to CounterFact and zsRE without test tuning.\n\n"
                "The clean column shows how often the model edited validation reversals where the requested answer was already preferred. It is a diagnostic on cutoff selection. Compare models at the same number of edits in Phase 79.")
    if n==79:
        return ("For each run we selected the highest-ranked 200 of 400 CounterFact and 100 of 200 zsRE requests. Subjects were screened for source failure. Three training seeds were paired across controllers. A, C and D differ only in request ranking. Their identical edits were measured once per seed and checked again in the independent replay. The evaluation therefore covers 12,600 policy outcomes from 9,000 distinct policy-by-case executions, before any replay.\n\n"
                "For CounterFact we compare mean answer log probabilities. Harm is the loss of one or more previously correct neighbor preferences. Lost counts the individual preferences. CF+ records eight additional contextual prompts. On zsRE, source and rephrase must both be fully correct under teacher forcing, with a newly complete rephrase and no lost locality tokens. The first token is measured on the rephrase. Skipped cases retain baseline scores.\n\n"
                "Only F versus G on strict CounterFact success was the primary comparison. The 95% intervals use 5,000 paired subject resamples after averaging over seeds, conditional on the fitted policies and locked selection decisions. They do not capture all training variation. Other contrasts are exploratory and unadjusted for multiplicity.")
    if n==80:
        return ("We forced each policy’s proposal on the same 100 randomly selected CounterFact cases from seed 2101 and generated 12 tokens per prompt. Source and rephrase measure case-insensitive target prefixes with a word boundary. Both counts matches on both prompts. New joint success requires strict preference success and both prefixes after editing when they were not both present before. The registered goal for F was 10 of 100.\n\n"
                "Neighbor losses count previously matching prefixes lost among two generated neighboring prompts per request. Selected shows how many of the 100 cases were also in the locked top 200. Selected joint counts joint successes among them. All seven versions passed the new joint test only on case 15026, the ChemAxon counterfactual. F ranked it below the selection cutoff. With no discordant paired outcomes, subject resampling cannot give an informative interval for the difference. This does not establish equivalence across models or seeds. A prefix can occur in a poor or repetitive answer, so the traces include complete generated snippets. Targets are requested counterfactual substitutions.")
    if n==81:
        return ("The MQuAKE sample contains 50 single-rewrite cases. First measures direct rewrite prefix matches. Any counts subjects with at least one accepted multi-hop prefix. Total counts correct multi-hop prefixes among 150 questions. Every selected strict zsRE success was independently replayed and tested with free generation on the source, rephrase and locality prompt.\n\n"
                f"On MMLU-Pro we used next-letter scoring for ten fresh questions in each of 14 categories. Three separate edits were applied to Qwen, each tested against the same 140 questions. The unedited model scored {general('')[0]//3}/140. Lost and gained show correctness flips across 420 paired observations. The individual columns use CounterFact case IDs. The baseline scored 50/140 on the first evaluation and was checked again after rollback of each block. A, C and D share the same patch and therefore the same forced responses. BoolQ measures the original and two adapted d1 heads on all 3,270 validation examples. Controllers sharing a head share its score. These are study-specific retention tests, not official leaderboard evaluations.")
    raise ValueError(n)

def table(rows):
    q=[]
    for i,r in enumerate(rows):
        t='td' if i else 'th'
        q.append('<tr>'+''.join('<'+t+'>'+html.escape(str(x)) for x in r)+'</tr>')
    return '<table>'+''.join(q)+'</table>'
def traces():
    hits=read('transfer_check8.done')['hits']
    lookup={r['index']:r for r in gen}
    for i,d in enumerate(ds[:650]):
        bench='CounterFact' if i<400 else 'zsRE' if i<600 else 'MQuAKE'
        subject=f"{i} · {d['id']} · {d['subject']} · {d['old']} → {d['new']}"
        parts=['<p><a href="runs/milestone8/freeze8.done">Calibration and lock</a> · Raw proposals · '+' · '.join(f'<a href="runs/milestone8/decisions_{j}.gz">{j}</a>' for j in seeds)+'']
        info=meta[i]
        parts.append(f' · <a href="runs/milestone8/trace_{480+i//20*20}.npz">Trace batch</a> · Offset {i%20} · First-token logit gap {info["actual"][0]-info["actual"][1]:+.2f} · Generated IDs {info["tokens"]}')
        if i<600:
            parts.append(f' · <a href="runs/milestone8/cf_{i//5*5}.gz">Full raw outcome</a></p>')
            r=cf[i] if i<400 else zs[i-400]
            rows=[['Run','Rank','Free','Layer','Scale','Entries','Inputs','Prior layer','Hidden before → after','Lost','Strict','P(strict)','P(harm)','Uncertainty','P(both prefixes)']]
            for v in alltags:
                t=r['events'][v]
                arm=d['arms'][v]
                change=t['change'][0]
                b=t['after'];a=r['before']
                if i<400:
                    y=event(a,b);txt=f'{a[1]:+.2f} → {b[1]:+.2f}'
                else:
                    y=zmetric(a,b);txt=f'{mean(a[1]):.2f} → {mean(b[1]):.2f}'
                p=arm.get('forecast')
                rows.append([v,arm['rank'],'yes' if arm['score']>lock['cuts'][v]['cut'] else '–',change['matrix']+' '+str(change['layer']),f"{change['strength']:.3f}",f"{change['entries_changed']:,}",change.get('inputs','–'),arm.get('first_layer','–'),txt,y[2],y[0],as_pct(p[4]) if p else '–',as_pct(p[2]),as_pct(arm['uncertainty']),as_pct(arm['generated'][2]) if 'generated' in arm else '–'])
            parts.append('<pre>'+html.escape('\n'.join('  '.join(map(str,r)) for r in rows))+'</pre>')
        else:parts.append('</p>')
        if i in lookup:
            q=lookup[i]
            parts.append('<p>Generated answers · first seed · all policies forced</p>')
            parts.append(table([['Prompt','Original',*names],*[[prompt,q['before'][j],*[q['events'][tag1(k)]['text'][j] for k in names]] for j,prompt in enumerate(q['prompts'])]]))
            parts.append('<p>Accepted answers · '+html.escape(', '.join(q['gold']))+'</p>')
            if i<400:parts.append('<p>Nearby targets · '+html.escape(', '.join(q['neighbors']))+'</p>')
            if i>=600:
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
    gpu=max(read(t['end']+'.done').get('peak',0) for t in ends)
    rows=[]
    for t in ends:
        rows.append([t['end'],t['exit'],t['seconds'],t['peak'],t['rests'],f"{t['ram']/2**20:.2f}",t['swap'],f"{t['writes']/2**20:.3f}"])
    diff=[(a,b) for r in cf[:4] for a,b in zip(r['reference'],r['before'][:10],strict=True)]
    return '\n\n'.join([
        f"**GPU execution** · {spec['preflight']['cuda']['name']}. The recorded stages took about {seconds/3600:.2f} hours including thermal rests, excluding gaps between jobs. There were {breaks} full thermal rests ({cool/60:.1f} minutes) and {pace/60:.1f} minutes of shorter pacing holds. The monitor reached {max(r['peak'] for r in ends)}°C. The guard uses 78°C as the pause trigger. A sampled peak can exceed that trigger before the worker fully stops. The largest reported PyTorch allocation was {gpu:,} MiB. This excludes driver and other processes.",
        f"**Memory** · The guard required a 5 GiB cgroup and zero swap allowance. The highest sampled cgroup peak was {high:,} bytes. The difference from the configured limit was {high-5*2**30:+,} bytes. Swap readings at stage ends were zero. RAM readings are cgroup high-water marks and can include earlier stages sharing the same scope.",
        f"**Storage** · Worker write counters sampled about {writes/2**20:.2f} MiB. They can miss final writes. They exclude publication of the notebook, report, guard logs and unrelated software. The guard checked a 12 MiB per-worker limit and prior stage totals before starting a new worker. No full model copies or optimizer states were saved.",
        "**Controls** · Workers required at least 7,900 MiB available host memory, 4,800 MiB free GPU memory and a launch temperature at or below 69°C. The guard paced work at 73°C and suspended at 78°C until 69°C. It was configured to stop on missing sensor data or an 80°C reading at the main check. Reference PyTorch kernels handled unavailable optional convolution and recurrent kernels.",
        mdtable(['Stage','Exit','Seconds','Peak °C','Rests','RAM MiB','Swap bytes','Sampled MiB'],rows),
        "**Checkpoints** · The runner commits each completed stage, each of 33 trace blocks, 32 training blocks, 20 validation blocks, 120 test blocks, 30 text generation blocks and three MMLU-Pro panels. A completed training seed stores the decisions, feedback and learning curves. Stopping within a seed requires repeating that seed. Completed stages are skipped on resume. No permanent changes were made to Qwen’s weights.",
        f"**Scoring** · {sum(t['fast'] for t in cf)} of 400 CounterFact cases used the audited short path after matching the reference on the original and the first edit. Other cases used the reference. We checked baseline restoration after each case and replayed six subjects across seven versions in a separate process. All {replay()} sampled edits reproduced the recorded change and both scores.",
        f"**Batch sensitivity** · An extra baseline check on the first four cases used ten prompts without CF+ alongside the registered 18-prompt batches. The maximum absolute score difference on the shared prompts was {max(abs(a-b) for a,b in diff):.5f}. Exactly {sum((a>0)!=(b>0) for a,b in diff)} of {len(diff)} preferences changed sign. Reported comparisons consistently use the 18-prompt layout.",
        "**Evidence** · [Protocol](runs/milestone8/protocol.json) · [Decision lock](runs/milestone8/freeze8.done) · [Replay](runs/milestone8/replay8.done) · [Generation](runs/milestone8/language8.done) · [MMLU-Pro](runs/milestone8/mmlu8.done) · [zsRE follow-up](runs/milestone8/transfer_check8.done) · [Training pairs](runs/milestone8/dose8.done) · [Monitor](runs/milestone8/monitor.jsonl) · [Worker log](runs/milestone8/progress.log)",
        "The next cell preserves the Milestone 8 programs. Earlier modules and the training evidence remain in the project. Run \x60.venv/bin/python -B milestone8_results.py --check\x60 to verify the saved measurements offline."])
def validation():
    setup()
    return ("Milestone 8 verified 480 paired training edits, 15,750 decisions including validation, 1,500 measured validation edits, 9,000 measured test edits, 480 hidden interventions, 42 exact replays, 150 generation cases, 2,940 MMLU-Pro responses across seven policies (2,100 independently scored) and 3,270 BoolQ labels.")

def manifest():
    files=list(ROOT.glob('milestone8*.py'))+[p for p in P.rglob('*') if p.is_file()]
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
    def md(text):return new_markdown_cell(text,metadata=dict(dwsp_m8_kind='narrative'))
    def block(k,count):
        out=[new_output('display_data',data={m:t},metadata={}) for m,t in outputs(k)]
        return new_code_cell("from milestone8_results import present\npresent("+repr(k)+")",outputs=out,execution_count=count,metadata={'dwsp_m8_kind':str(k)})
    toc=' · '.join(f'[{n}](#phase-{n})' for n in titles)
    models=mdtable(['ID','Controller'],[[k,spec['versions'][k]] for k in names])
    cells=[md('<a id="m8-index"></a>\n## Milestone 8 results · Can d1 predict harm and improve generated answers?\n\n'+headline()+'\n\n'+target_table()+'\n\n'+models+'\n\n'+checks+'\n\n**Phases** '+toc+' · [Traces](#m8-traces) · [Run log](#m8-resources)')]
    for n in titles:
        cells.extend([md(f'<a id="phase-{n}"></a>\n## Phase {n} · {titles[n]}\n\n'+notes(n)+'\n\n[Milestone 8 index](#m8-index)'),block(n,n-73)])
    cells.extend([md("""<a id="m8-traces"></a>
## Decisions and observed changes

A rank of 200 or less on CounterFact or 100 or less on zsRE means the policy selected this case. Free shows the validation cutoff decision. C and D rescore A’s exact edit. The lock and raw proposals reproduce each ranking. Prior layer shows the initial choice when available. The archive keeps the exact executed controls. Every distinct proposal was measured independently. Hidden shows the rephrase preference margin on CounterFact and teacher-forced token accuracy on zsRE. Strict is a binary indicator."""),block('traces',9),md('<a id="m8-resources"></a>\n## Run log and programs'),block('resources',10)])
    code=''.join('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>' for p in sorted(ROOT.glob('milestone8*.py')))
    cells.append(new_code_cell("from pathlib import Path\nimport html\nfrom IPython.display import HTML, display\nfor p in sorted(Path('.').glob('milestone8*.py')):\n    display(HTML('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>'))",outputs=[new_output('display_data',data={'text/html':code})],execution_count=11,metadata={'dwsp_m8_kind':'programs','dwsp_inputs':manifest()}))
    cells.append(md('## Milestone 8 conclusion\n\n'+conclusion()+'\n\n[Milestone 8 index](#m8-index) · [Project contents](#contents)'))
    return cells
def verify_section(book):
    status=validation()
    cells=[c for c in book['cells'] if c['metadata'].get('dwsp_milestone')==8]
    blocks={c['metadata'].get('dwsp_m8_kind'):c for c in cells if c['cell_type']=='code'}
    check(len(cells)==24 and len(blocks)==11,'Unexpected section size')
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
        verify_section(mn.extended(mn.read(mn.MASTER),8,'milestone-08','Can d1 predict harm and improve generated answers?',cells))
        mn.append_section(8,'milestone-08','Can d1 predict harm and improve generated answers?',cells)
    if sys.argv[1:] in (['--append'],['--check']):
        print(verify_section(mn.read(mn.MASTER)))
    else:print(validation())
