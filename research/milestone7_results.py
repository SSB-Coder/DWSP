"""Offline reconstruction and verification of Milestone 7, without model execution."""
import base64,gzip,html,io,json,sys
from functools import lru_cache
from pathlib import Path
from statistics import mean
from collections import Counter
import numpy as np
from milestone2_results import check,sha,auroc,mdtable,starts,as_pct
ROOT=Path(__file__).resolve().parent
P=ROOT/'runs/milestone7'
oldsha='039f2fdd43ee390770cb45e7bed0e4dd1d36f3f6c76340ccf76fd1b72b13b76a'
spec=json.loads((P/'protocol.json').read_text())
names=spec['versions']
seeds=spec['seeds']
titles={66:'Which matters more, selection or editing?',67:'Which Qwen weights actually changed?',68:'Can d1 anticipate success and harm?',69:'What did the controllers learn during training?',70:'Do revisions help when the requests stay fixed?',71:'When would the controllers abstain?',72:'Eight versions at equal coverage',73:'Do the changes carry over to generated answers?'}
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
    global meta,dev
    check(sha(P/'protocol.json')==read('register.done')['sha'],'Registration')
    for f,h in spec['hashes'].items():check(sha(ROOT/'data'/f)==h,'Dataset '+f)
    check(read('../../data/mquake_v2.json.gz')['sha']==spec['mqhash'],'Multi-hop source')
    check(len(set(spec['train']+spec['validation']+spec['cf']))==880,'CounterFact splits')
    check(sha(P/'requests.safetensors')==read('requests7.done')['hash'],'d1 requests')
    meta=[];dev=[]
    for key in ('capture7','develop6'):
        record=read(key+'.done' if key=='capture7' else '../milestone6/develop6.done')
        for j,digest in enumerate(record.get('files',record.get('hashes'))):
            p=P/(f'trace_{480+j*20}.npz' if key=='capture7' else f'../milestone6/dev_{j*20}.npz')
            check(sha(p)==digest,'Changed block '+str(p))
            with np.load(p) as z:
                check(z['fine'].shape[1:]==(24,32,4),'Channel traces')
                if key=='capture7':meta.extend(json.loads(gzip.decompress(z['meta'].tobytes())))
                else:dev.extend(json.loads(gzip.decompress(z['rows'].tobytes())))
    check([r['index'] for r in dev]==record['panel'] and len(dev)==128,'Development')
    for r in dev:
        check(r['id']==spec['train'][r['index']] and len(r['trials'])==12,'Training-only edits')
        for t in r['trials']:verify_trial(r,t)
    check([r['id'] for r in meta]==[r['id'] for r in ds],'Trace keys')
def verify_trial(row,t):
    check(event(row['before'],t['margins'])[:3]==[t['strict'],t['harm'],t['lost']],'Training outcome mismatch')
    check(t['delta']['entries_changed']>0,'Empty edit')

@lru_cache(None)
def setup():
    global ds,cf,zs,gen,lock,log,mmlu,blind,forecasts,fits,rewards
    ds=dataset()
    norm=lambda d:' '.join(d['subject'].casefold().split())
    subjects=set(map(norm,ds))
    check(len(subjects)==650,'Duplicate subjects')
    for phase in (3,4,5):
        check(subjects.isdisjoint(map(norm,read('../milestone%d/actions.gz'%phase)[:320])),'Earlier subjects')
    import milestone6_results as old
    check(subjects.isdisjoint(map(norm,old.dataset())),'Repeated M6 subject')
    for phase in (1,2,3,4,5,6):
        check(set(spec['mmlu']).isdisjoint(read('../milestone%d/protocol.json'%phase)['mmlu']),'MMLU-Pro overlap')
    check_training()
    lock=read('freeze7.done')
    run=read('evaluate7.done')
    check(sha(P/'protocol.json')==lock['protocol'] and sha(P/'freeze7.done')==run['lock']==read('blind7.done')['commit'],'Broken lock')
    forecasts={'impact':{},'post':{}}
    fits=[];rewards=[]
    val=batches('validation_{}.gz',lock['files'])
    check(len(val)==100 and [v['id'] for v in val[:80]]==spec['validation'],'Validation subjects')
    for j,s in enumerate(seeds):
        name=f'decisions_{s}.gz'
        check(sha(P/name)==lock['digests'][j]==read(f'fit7{j+1}.done')['digest'],'Decision hash')
        run7=read(name)
        fits.append(run7['training']);rewards.append(run7['feedback'])
        check(set(fits[-1])==set('MNDEFGH') and all(len(fits[-1][k]['loss'])==8 and fits[-1][k]['drift']>0 for k in 'MN'),'Training epochs or drift')
        check(all(len(fits[-1][k])==16 and np.isfinite(fits[-1][k]).all() for k in 'DEFGH'),'Calibration history')
        check(fits[-1]['D']==fits[-1]['F'] and fits[-1]['E']==fits[-1]['G'],'Matched controllers')
        check([r['index'] for r in rewards[-1]]==spec['online_panel'],'Feedback indices')
        for r in rewards[-1]:
            check(r['id']==spec['train'][r['index']] and set(r['events'])=={'M','N'},'Feedback overlap')
            for t in r['events'].values():verify_trial(r,t)
        for tag,a in run7['actions'].items():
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
        for tag,t in run7['predictions'].items():
            for what in forecasts:forecasts[what][tag]=t[what]
    check(all(set(d['arms'])==set(alltags) for d in ds) and len(alltags)==22,'Arms')
    rows=batches('cf_{}.gz',run['files'])
    check(len(rows)==600 and all(len(t['events'])==22 for t in rows),'Coverage')
    for i,r in enumerate(rows):
        check(r['id']==ds[i]['id'] and set(r['events'])==set(alltags),'ID or event mismatch')
        check(len(r['before'])==(18 if i<400 else 3),'Baseline')
        for tag,t in r['events'].items():
            a=ds[i]['arms'][tag];z=t['change'][0]
            check(a['layers']==[z['layer']] and z['matrix']==('up' if a['up'] else 'down') and z['entries_changed']>0 and z['delta_l2']>0,'Executed edit')
            if i<400:check(len(t['after'])==18 and np.isfinite(t['after']).all(),'Paired margins')
            else:check(list(map(len,t['after']))==list(map(len,r['before'])),'Token coverage')
            if tag[0]!='C':
                check(len(a['groups'])==32 and len(a['forecast'])==5 and all(0<=q<=1 for q in a['forecast']),'Missing group or forecast')
                check(z['inputs']==192*max(4,min(16,round(a['fine']*16))),'Sparse channels')
            if tag[0] in 'FG':
                base=ds[i]['arms'][('D' if tag[0]=='F' else 'E')+tag[1:]]
                check(a['first_layer']==base['layers'][0] and abs(a['pre_score']-base['score'])<1e-5 and a['score']>=base['score']-1e-5,'Revision order')
    cf,zs=rows[:400],rows[400:]
    blind=read('blind.gz')
    check(sha(P/'blind.gz')==read('blind7.done')['digest'] and [r['id'] for r in blind]==[ds[i]['id'] for i in spec['blind_panel']],'Interventions')
    gen=batches('gen_{}.gz',read('language7.done')['files'])
    check([r['index'] for r in gen]==spec['generation']+list(range(600,650)),'Generation coverage')
    for r in gen:
        check(r['id']==ds[r['index']]['id'] and set(r['events'])=={tag1(k) for k in names},'Generation events')
        if r['index']<600:
            for v,t in r['events'].items():check(t['change']==rows[r['index']]['events'][v]['change'],'Generation patch')
    mmlu=read('mmlu7.done')
    for i in spec['general']:
        part=read(f'mmlu_block_{i}.json')
        check(part['id']==i and set(part['after'])=={tag1(k) for k in names},'MMLU-Pro tags')
        check(part['before']==mmlu['before'] and part['after']==mmlu['events'][str(i)] and part['lock']==sha(P/'freeze7.done'),'MMLU block verification')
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
    check(sha(P/'boolq.gz')==read('fit71.done')['bool_hash'],'BoolQ evidence')
    b=read('boolq.gz')
    check([answers[i] for i in b['ids']]==b['gold'] and sorted(b['ids'])==list(range(3270)),'BoolQ labels')
    for v,p in b['scores'].items():check(((np.array(p)>=.5)==b['gold']).sum()==read('fit71.done')['retention']['right'][v],'BoolQ agreement')
    log=[json.loads(v) for v in (P/'monitor.jsonl').read_text().splitlines()]
    check(all(t['swap']==0 and t['peak']<=79 and t['writes']<=12*2**20 for t in log if 'end' in t),'Sensor limits')
    check(all(t['free'][0]>=7900 and t['free'][1]>=4800 and t['temp']<=69 for t in log if 'start' in t),'Launch headroom')
    check(all(len(q['after'])==8 and all(len(v)==140 for v in q['after'].values()) for q in [read(f'mmlu_block_{i}.json') for i in spec['general']]),'MMLU-Pro outputs')
    check(all(len(r['events'])==8 and all(len(v['text'])==len(r['prompts']) for v in r['events'].values()) for r in gen),'Open generation')
    check(len(read('replay7.done')['checks'])==48,'Replay coverage')
    followup=read('transfer_check7.done')
    check(followup['source']==sha(P/'evaluate7.done'),'Transfer evidence')
    observed={(t['index'],t['tag']) for t in followup['hits']}
    selected={(i+400,tag) for tag in alltags for i in np.flatnonzero(values(tag,z=True)[:,1])}
    check(selected==observed and len(observed)==len(followup['hits']),'Follow-up sample')
    for t in followup['hits']:
        check(t['exact'],'Independent zsRE replay')
        check(t['matched']==[starts(q,[t['target']]) for q in t['after'][:2]],'Generated answer check')
        check(ds[t['index']]['id']==t['id'] and ds[t['index']]['new']==t['target'],'Target')
    check(replay()==48,'Exact edit replay failed')
    check({t['end'] for t in log if 'end' in t and t['exit']==0}==set('register requests7 capture7 fit72 fit73 fit71 freeze7 blind7 evaluate7 replay7 language7 mmlu7 transfer_check7'.split()),'Stage count')
    current=read('fit71.done')['retention']['right']
    check(all(current[tag1(k)]==current['N' if k in 'BH' else 'M'] for k in 'ABDEFGH'),'BoolQ sharing')
    check(set(spec['cf']).isdisjoint(spec['train']+spec['validation']),'Split integrity')
    check(all(len(t['before'])==len(t['prompts']) and len(t['prompts'])==(2 if t['index']<400 else 4) for t in gen),'Generation prompts')
    check(len(ds)==650 and len(cf)==400 and len(zs)==200 and len(gen)==100,'Complete panel')
    pause=read('pause_60.json')
    for f,h in pause['sha256'].items():
        if f.startswith(('runs/milestone7/','milestone7')):check(sha(ROOT/f)==h,'Checkpoint '+f)
    check(pause['sha256']['DWSP_master.ipynb']==oldsha and pause['next_case_id']==gen[60]['id'],'Resume boundary')
    for rec in log:
        for f,h in rec.get('code_hash',{}).items():check(sha(ROOT/f)==h,'Changed worker '+f)
    check(all(len(np.ravel(v['delta']))==12 for v in blind) and len(blind)==40,'Intervention count')
    check(all(len(t['trajectory'])==4 for i in spec['blind_panel'] for t in cf[i]['events'].values()),'Margin trajectory')
    check(all(sum(t['action']['mode']=='sparse' for t in r['trials'])==6 for r in dev),'Sparse supervision')
    check([t['index'] for t in gen]==read('language7.done')['indices'],'Recorded generation order')
    check(all(len(t['events'])==len(alltags) for t in val),'Validation coverage')
    check(set(mmlu['events'][str(spec['general'][0])])=={tag1(k) for k in names},'MMLU runs')
    check(set(spec['targets'])=={'strict','harm','lost','strict_auc','harm_auc','zs','causal_rho','final_rho','advantage'},'Protocol targets')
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
    rng=np.random.default_rng(660073)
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
    a,b=gen[:50],gen[50:]
    chain=[[starts(q,r['gold']) for q in answer(r)[1:]] for r in b]
    return [hits(a,0),hits(a,1),sum(starts(answer(r)[0],[ds[r['index']]['new']]) for r in b),sum(map(any,chain)),sum(map(sum,chain))]
def general(k):
    base=np.array(mmlu['gold'])==mmlu['before']
    after=np.array([r[tag1(k)] if k else mmlu['before'] for r in mmlu['events'].values()])==mmlu['gold']
    check(after.shape==(3,140),'Capability coverage')
    return [int(after.sum()),100*(after.mean()-base.mean()),int((base&~after).sum()),int((~base&after).sum()),int((base&~after).any(0).sum())]
def boolacc(k):
    if k=='C':return 'N/A'
    return read('fit71.done')['retention']['right'][tag1(k) if k else 'base']
def replay():
    checks=read('replay7.done')['checks']
    check(len(checks)==48 and len({(t['index'],t['tag']) for t in checks})==48,'Replay count')
    return sum(all(t[k] for k in ['before','after','change']) for t in checks)

def rank(a):
    a=np.array(a).flatten()
    return (a[:,None]>a).sum(1)+.5*(a[:,None]==a).sum(1)
def corr(a,b):
    x=rank(a);y=rank(b)
    return np.corrcoef(x,y)[0,1] if x.std()*y.std()>0 else 0.
def rho(k):
    a=np.mean([[corr(p,np.abs(r['delta'])) for p,r in zip(forecasts['impact'][v],blind,strict=True)] for v in tags(k)],0)
    return [a.mean(),*np.quantile(np.random.default_rng(660073).choice(a,(5000,len(a))).mean(1),[.025,.975])]
def post(k):
    out=[]
    for v in tags(k):
        diff=np.array([np.subtract(cf[i]['events'][v]['trajectory'],cf[i]['initial']) for i in spec['blind_panel']])
        actual=np.sign(diff)*np.log1p(abs(diff))
        p=np.array(forecasts['post'][v])
        out.append([np.abs(p-actual).mean(),np.abs(actual).mean(),corr(p[:,-1],actual[:,-1])])
    return np.mean(out,0)

def targets():
    s,h=total('G')[1:3]/2;z=total('G',z=True)[1]
    sa,ha=pred('G')[:2]
    gap=gaps('G','H')[0]
    lost=total('G')[3]/2;r=rho('G')[0]
    return [['Strict / 100','≥ 30',f'{s:.1f}',s>=30],['Harmful / 100','≤ 15',f'{h:.1f}',h<=15],
      ['Neighbors lost / 100','≤ 20',f'{lost:.1f}',lost<=20],
      ['Intervention rank correlation','≥ 0.70',f'{r:.3f}',r>=.7],
      ['Strict AUROC','≥ 0.80',f'{sa:.3f}',sa>=.80],['Harm AUROC','≥ 0.80',f'{ha:.3f}',ha>=.8],
      ['Final change rank','≥ 0.60',f'{post("G")[2]:.3f}',post('G')[2]>=.60],['zsRE strict / 100','≥ 20',f'{z:.1f}',z>=20],
      ['G minus H strict','95% lower bound > 0',ci(gap),gap[1]>0]]
def target_table():
    return mdtable(['G · primary version','Target','Measured','Result'],[[*t[:3],'Met' if t[-1] else 'Missed'] for t in targets()])



pairs=['AA','AB','BA','BB','GG','GH','HG','HH']
learned='ABDEFGH'
captions={
 66:'Real outcomes of changing the editor while keeping the selected requests fixed.',
 67:'Each row gives the share of proposals aimed at each Qwen layer. The same color scale applies to all rows.',
 68:'Average forecasts and observed frequencies on all 400 CounterFact proposals per seed.',
 69:'Training loss for the three outcome models. Contrastive training adds a term to the loss.',
 70:'Paired changes from revising the same 400 requests, averaged over three seeds.',
 71:'Decisions under the validation cutoff, with strict successes and harmful edits shown within the total.',
 72:'All eight versions at 50% coverage. Each dot shows one seed. The bars show averages.',
 73:'First-seed generation under isolated edits and changes in MMLU-Pro correctness across three edits.'}

@lru_cache(None)
def cross(pair):
    a,b=pair
    return np.mean([values(a+str(s))[:,0,None]*values(b+str(s),'forced')[:,1:4] for s in seeds],axis=0).sum(0)/2

def weight_row(k):
    edits=[r['events'][v]['change'][0] for v in tags(k) for j,r in enumerate(cf) if ds[j]['arms'][v]['rank']<=200]
    return [k,*changes(k)[1:5],*[f"{mean(t[key] for t in edits):.3f}" for key in ['strength','delta_l2']],as_pct(mean(t['relative_l2'] for t in edits)),changes(k)[-1]]

@lru_cache(None)
def revised(k):
    old={'F':'D','G':'E'}[k]
    rows=[]
    for v,w in zip(tags(k),tags(old),strict=True):
        actions=[r['arms'][v] for r in ds[:400]]
        diff=values(v,'forced')-values(w,'forced')
        rows.append([sum(a['score']>a['pre_score'] for a in actions),
            sum(a['layers'][0]!=a['first_layer'] for a in actions),
            *(int((diff[:,col]==sign).sum()) for col in [1,2] for sign in [1,-1]),
            *diff[:,1:4].sum(0)])
    return np.mean(rows,0)

def series(k):
    return np.array([f[k] for f in fits])
def online(k):
    return np.asarray([[sum(r['events'][k][m] for r in rows) for m in ['strict','harm','lost']] for rows in rewards])

def paired_open(k):
    v=tag1(k)
    rows=[]
    strict=values(v,'forced')[:,1]
    for q in gen[:50]:
        i=q['index']
        hit=strict[i]
        after=q['events'][v]['text']
        matches=[starts(t,q['gold']) for t in after]
        was=all(starts(t,q['gold']) for t in q['before'])
        rows.append([hit,all(matches),hit and matches[1],hit and all(matches),hit and all(matches) and not was])
    return [k,*np.array(rows,dtype=int).sum(0)]
def examples():
    rows=[]
    for q in gen[:50]:
        i=q['index']
        if q['id'] not in (21770,20651,9359):continue
        t=tag1('G');a=ds[i]['arms'][t]
        z=q['events'][t]['change'][0]
        x=cf[i];b=x['events'][t]['after']
        strict,harm,lost=event(x['before'],b)[:3]
        brief=lambda s:html.escape(' '.join(s.split())[:42])
        rows.append([q['id'],ds[i]['subject'],ds[i]['new'],a['rank'],z['layer'],f"{z['strength']:.3f}",strict,lost,brief(q['before'][1]),brief(q['events'][t]['text'][1])])
    return mdtable(['Case','Subject','Target','Rank','Layer','Scale','Strict','Lost','Rephrase before','Rephrase after'],rows)
def open_rows():
    return [['Before' if not k else k,*genhits(k),general(k)[0],*general(k)[2:4],f'{general(k)[1]:+.2f}',boolacc(k)] for k in ['',*names]]
def counts(xs):return [f'{x:.1f}' for x in xs]
def seed_counts(k,z=False):
    return np.asarray([values(t,z=z)[:,1:4].sum(0)/(1 if z else 2) for t in tags(k)])
def before_after(z):
    q=[]
    for k in ['',*names]:
        a=avg(k or 'C','selected' if k else 'base',z)
        q.append([k or 'Before',*counts(a[:,:4].sum(0)),*[as_pct(x) for x in a[:,4:].mean(0)]])
    return mdtable(['Version','Edits','Strict','Harmful','Lost','Source','Rephrase','Locality' if z else 'Nearby','First token' if z else 'CF+'],q)

def tab(n):
    join='\n\n'.join
    if n==66:
        return mdtable(['Selector','Editor','Strict / 100','Harmful / 100','Lost / 100'],[[*k,*counts(cross(k))] for k in pairs])
    if n==67:
        return mdtable(['Version','Proposals','Up','Layer 0','Layers used','Scale','Change L2','Relative L2','Entries (M)'],[weight_row(k) for k in names])
    if n==68:
        return join([mdtable(['Version','Strict AUC','Harm AUC','Strict Brier','Harm Brier','Predicted strict','Actual strict','Predicted harm','Actual harm'],
            [[k,*[f'{v:.3f}' for v in pred(k)[:4]],*[as_pct(pred(k)[j]) for j in [4,6,5,7]]] for k in learned]),
            '**Hidden intervention and trajectory checks on 40 subjects**',
            mdtable(['Version','Effect rank (95% CI)','Change MAE','Zero-change MAE','Final rank'],[[k,ci3(rho(k)),*[f'{x:.3f}' for x in post(k)]] for k in learned])])
    if n==69:
        return join([mdtable(['Head','Seed','Drift','Feedback trials','Strict','Harmful','Lost'],[[k,s,f"{fits[j][k]['drift']:.3f}",len(rewards[j]),*online(k)[j]] for k in 'MN' for j,s in enumerate(seeds)]),
            mdtable(['Outcome model','Seed','Epoch 1','Epoch 16'],[[label,s,f'{series(k)[j,0]:.4f}',f'{series(k)[j,-1]:.4f}'] for k,label in zip('DEH',['D / F','E / G','H']) for j,s in enumerate(seeds)])])
    if n==70:
        return join([mdtable(['Pair','Score rose','New layer','Strict gained','Strict lost','New harm','Harm avoided','Net strict','Net harm','Net lost facts'],[[pair,*counts(revised(pair[-1]))] for pair in ['D → F','E → G']]),
            '**All proposals executed on the same 400 subjects**',summary('forced',models='DEFGH')])
    if n==71:
        return join([mdtable(['Version','Cutoffs in seed order','Edits','Skipped','Strict','Harmful','Lost'],[[k,' / '.join(f"{lock['cuts'][t]['cut']:.3f}" for t in tags(k)),*counts([total(k,'free')[0],400-total(k,'free')[0],*total(k,'free')[1:]])] for k in names]),
            '**zsRE with the same cutoffs, out of 200**',summary('free',True)])
    if n==72:
        return join([mdtable(['Version','CF strict / 100','CF harmful / 100','CF lost / 100','zsRE strict / 100','zsRE harmful / 100','zsRE lost / 100'],[[name(k),*counts(total(k)[1:]/2),*counts(total(k,z=True)[1:])] for k in names]),
            '**CounterFact across 400 subjects including unchanged skips**',before_after(False),
            '**zsRE across 200 subjects including unchanged skips**',before_after(True),
            '**Per-seed CounterFact counts, 200 selected per run**',mdtable(['Version','Seed','Strict','Harmful','Lost'],[[k,t[1:],*map(int,values(t)[:,1:4].sum(0))] for k in names for t in tags(k)]),
            '**Paired differences per 100 selected, with 95% intervals**',
            mdtable(['Comparison','Strict','Harmful','Lost'],[[a+' minus '+b,*map(ci,gaps(a,b))] for a,b in ('GH','GA','GE','FD','AB')])])
    if n==73:
        extra=[]
        for t in read('transfer_check7.done')['hits']:
            for prompt,b,a in zip(t['prompts'],t['before'],t['after'],strict=True):
                def fmt(s):return html.escape(' '.join(s.split()))
                extra.append([t['id'],t['tag'],fmt(t['target']),fmt(prompt),fmt(b),fmt(a)])
        return join([mdtable(['Version','CF source','CF rephrase','MQ first','MQ any','MQ total','MMLU right','Lost','Gained','Δ pp','BoolQ right'],open_rows()),
          '**How often did a strict preference success also appear in free text?**',
          mdtable(['Version','Strict / 50','Both prefixes / 50','Strict + rephrase prefix','Strict + both prefixes','Strict + newly both'],[paired_open(k) for k in names]),
          '**Three illustrative G edits, chosen after evaluation**',examples(),
          '**Separate MMLU-Pro counts, 140 questions per column**',
          mdtable(['Version',*[str(ds[i]['id']) for i in spec['general']]],[[k or 'Before',*[int(np.sum(np.array(part[tag1(k)] if k else mmlu['before'])==mmlu['gold'])) for part in mmlu['events'].values()]] for k in ['',*names]]),
          '**Open generation on every selected strict zsRE hit**',mdtable(['ID','Run','Edit target','Prompt','Before','After'],extra) if extra else 'No selected hits.',
          '**Registered targets**',target_table()])
    raise ValueError(n)
def ci3(row):return f'{row[0]:.3f} [{row[1]:.3f}, {row[2]:.3f}]'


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
        if n!=72:ax.bar_label(bars,labels=[format(i,fmt) for i in x],padding=5,color=ink,fontsize=9)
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
        if n==66:
            head('Separate the choice of request from the edit','CounterFact   /   200 requests selected per seed   /   Outcomes per 100 selected')
            a,b=fig.subplots(1,2)
            rows=[i+' → '+j for i,j in pairs]
            bars(a,rows,[cross(p)[0] for p in pairs],'Selector → editor     ·     Strict successes',blue,lim=38)
            bars(b,rows,[cross(p)[1] for p in pairs],'Selector → editor     ·     Harmful edits',red,lim=38)
            for ax in (a,b):ax.axhline(3.5,color=gray,lw=1)
        elif n==67:
            head('Where each controller applied the edit','CounterFact   /   Share of proposals per layer (%)   /   Rows sum to 100% before rounding')
            a=fig.subplots()
            m=np.asarray([100*np.bincount(layers(k),minlength=24)/len(layers(k)) for k in names])
            cmap=mpl.colors.LinearSegmentedColormap.from_list('teal',['#f1f6fa','#31958c','#104758'])
            a.imshow(m,vmin=0,vmax=40,cmap=cmap,aspect='auto')
            a.set_xticks(range(24));a.set_yticks(range(8),labels)
            a.set_xlabel('Qwen decoder layer   ·   Labels show shares of at least 1%. Color saturates at 40%.',labelpad=15)
            a.tick_params(length=0,pad=8)
            for (i,j),v in np.ndenumerate(m):
                if v>=1:a.text(j,i,f'{v:.0f}',color='white' if v>=18 else ink,ha='center',va='center',size=9)
        elif n==68:
            head('Confidence and outcomes diverged','All 400 CounterFact proposals per seed (%)   /   C has no learned forecast')
            for j,a in enumerate(fig.subplots(1,2)):
                frame(a,['Strict successes','Harmful edits'][j],list(learned))
                for i,k in enumerate(learned):
                    x,y=100*pred(k)[[4+j,6+j]]
                    a.plot([x,y],[i,i],color=gray,lw=2)
                    a.scatter([x,y],[i,i],c=[accent,[blue,red][j]],s=65,zorder=3)
                a.set_xlim(0,[62,31][j])
                key(a,['Forecast','Observed'],[accent,[blue,red][j]])
        elif n==69:
            head('Loss fell on the training examples','16 epochs   /   Each thin line is one seed. The bold lines show the means for each outcome model.')
            for a,group,title in zip(fig.subplots(1,2),['D','EH'],['Outcome loss','Outcome + contrastive loss']):
                a.set_title(title,loc='left',pad=14,fontsize=12,weight='bold')
                for k in group:
                    c={'D':accent,'E':blue,'H':red}[k]
                    x=np.arange(1,17)
                    a.plot(x,series(k).T,lw=1,color=c,alpha=.32)
                    a.plot(x,series(k).mean(0),lw=2.7,color=c,label={'D':'D / F','E':'E / G','H':'H'}[k])
                a.set_xticks([1,4,8,12,16])
                a.set_xlabel('Epoch',labelpad=8)
                a.grid(axis='y',color='#e1e8ee')
                a.legend(frameon=False)
        elif n==70:
            head('A higher score rarely translated into a new success','All 400 CounterFact requests per seed   /   Each row counts a change after two additional revision steps')
            fig.subplots_adjust(left=.17,wspace=.65)
            for a,k,title in zip(fig.subplots(1,2),'FG',['D → F   ·   Revision alone','E → G   ·   With contrastive loss']):
                bars(a,['Score rose','Layer changed','Strict gained','Strict lost','New harm','Harm avoided'],revised(k)[:6],title,[accent,gray,blue,red,red,blue],lim=470)
        elif n==71:
            head('The validation cutoff changes how often each model acts','CounterFact   /   Counts out of 400 requests per seed   /   Skipped requests are unchanged')
            a=fig.subplots()
            frame(a,'Executed edits',labels)
            y=np.arange(8);t=np.asarray([total(k,'free') for k in names])
            x=t[:,0]-t[:,1]-t[:,2]
            for v,c,l in zip([t[:,1],t[:,2],x],[blue,red,gray],[0,t[:,1],t[:,1]+t[:,2]]):a.barh(y,v,left=l,height=.59,color=c)
            for i,v in enumerate(t[:,0]):a.text(v+4,i,f'{v:.1f}',va='center',size=9)
            a.set_xlim(0,400)
            key(a,['Strict','Harmful','Other executed edits'],[blue,red,gray])
        elif n==72:
            head('CounterFact results at the same editing budget','Per 100 selected edits   /   Bars show the mean. Dots show the three seeds, or one run for the fixed rule C.')
            for j,a in enumerate(fig.subplots(1,2)):
                bars(a,labels,[total(k)[j+1]/2 for k in names],['Strict successes   ·   Higher is better','Harmful edits   ·   Lower is better'][j],['#93cfc7','#f2b19d'][j],lim=42)
                for i,k in enumerate(names):
                    x=seed_counts(k)[:,j]
                    a.text(41,i,f'{x.mean():.1f}',ha='right',size=10,weight='bold',va='center')
                    a.scatter(x,i+np.arange(len(x))*.14-(len(x)-1)*.07,s=24,c=ink,edgecolors='white',linewidths=.5,zorder=3)
                a.set_xticks([0,10,20,30])
                a.axvline([30,15][j],color=ink,ls='--',lw=1)
            fig.text(.09,.04,'Dashed lines mark the registered targets for G.',color=ink,fontsize=9)
        elif n==73:
            head('Free answers and general knowledge','First seed   /   50 CounterFact edits and 50 MQuAKE edits   /   Three separate edits on 140 MMLU-Pro questions')
            fig.subplots_adjust(left=.105,wspace=.38)
            axes=fig.subplots(1,3)
            rows=['Before',*names];runs=['',*names]
            for j,a in enumerate(axes[:2]):
                bars(a,rows,[genhits(k)[1+j] for k in runs],['CF rephrase  /  50','MQ first hop  /  50'][j],[blue,accent][j],'.0f',lim=max(5,max(genhits(k)[1+j] for k in runs)+2))
            fig.text(.10,.033,'No version produced a multi-hop target prefix on any of the 50 MQuAKE cases.',fontsize=9)
            a=axes[2];frame(a,'MMLU-Pro  /  420',rows)
            for j,c in enumerate([red,blue]):
                a.barh(np.arange(9)+(-.17 if j==0 else .17),[general(k)[2+j] for k in runs],height=.32,color=c)
            key(a,['Lost','Gained'],[red,blue])
            a.xaxis.set_major_locator(MaxNLocator(4,integer=True))
        buf=io.BytesIO()
        fig.savefig(buf,format='png',metadata={'Software':'DWSP'})
        fig.clear()
        return buf.getvalue()


def lead():
    return (f"On 400 fresh CounterFact requests, d1’s revised edits achieved {total('G')[1]/2:.1f} strict successes per 100 selected. "
            f"The matched head trained from random initialization achieved {total('H')[1]/2:.1f}. The difference was uncertain. Both damaged nearby facts on roughly one in four edits.")
def headline():
    return lead()+"\n\nThe primary comparison was G against H. Their paired difference was "+ci(gaps('G','H')[0])+" strict successes per 100 selected (95% interval). "+f"G met {sum(t[-1] for t in targets())} of nine registered targets. We kept the original model weights unchanged between trials."
def transfer():
    hits=read('transfer_check7.done')['hits']
    if not hits:return 'There were no selected strict zsRE hits to replay.'
    check(len(hits)==1 and hits[0]['tag']=='H2101' and hits[0]['id']==14582 and hits[0]['target']=='Nintendo' and all('Nintendo' in t for t in hits[0]['before'][:2]),'zsRE interpretation')
    return ("Across all versions and seeds, H2101 had the sole selected strict zsRE success. "
            "The replay reproduced both target prefixes. Unedited Qwen already named Nintendo in both completions. The edit moved Nintendo to the beginning. This change in wording gives no evidence that Qwen learned a new fact.")
def conclusion():
    g=genhits('G')
    return (f"**The study found no clear advantage for the pretrained head.** Using H to choose the requests and G to edit them gave {cross('HG')[0]:.1f} strict successes per 100, versus {cross('GG')[0]:.1f} when G did both. "
            f"Across all 400 requests, G gained {revised('G')[2]:.1f} strict successes but lost {revised('G')[3]:.1f} that E had already achieved. It avoided more harmful edits than it introduced. "
            "A weakness was judging an edit before trying it. The forecast gave too much credit for success and too little weight to damage.\n\n"
            f"**Transfer remained limited.** G produced the target prefix on {g[1]} of 50 CounterFact rephrases and at least one correct multi-hop prefix on {g[3]} of 50 MQuAKE cases. "
            f"It had {total('G',z=True)[1]:.1f} strict zsRE hits per 100 selected. "+transfer()+"\n\n"
            "**Interpretation.** The study supports controlled, temporary changes to Qwen. It does not establish reliable self-editing or a general improvement to Qwen. A useful next test would train on disjoint, difficult near-miss edits and calibrate the risk of losing a fact on a separate split before allowing revisions. Leave these test subjects out of training.")
def notes(n):
    if n==66:
        return (f"Each row pairs one controller’s top 200 requests with another controller’s recorded edits on those same requests. The comparison uses all 400 available outcomes for each editor, so there is no guesswork about a skipped edit. "
                f"Switching from G’s selection to H’s raised G’s success count from {cross('GG')[0]:.1f} to {cross('HG')[0]:.1f} per 100. With H selecting, the two editors tied on strict success to one decimal. These swaps are descriptive.\n\n"
                "A and B reconstruct the two combined heads from Milestone 6 using its training recipe. G and H add outcome modeling and revision. A and G adapt the pretrained d1-Omni-600M head. B and H train a matched head from random initialization. All four use the same pretrained request representations. C is a fixed layer-zero rule.")
    if n==67:
        return (f"G used {len(set(layers('G')))} of 24 layers. The learned controllers supplied the layer, channel scores and continuous parameters. The executor chose the highest-scoring groups of 192 input channels and constructed a rank-one change from Qwen3.5-2B-Base activations and gradients. The sparse path was restricted to down projections. The experiment did not give d1 unconstrained control of individual weights.\n\n"
                "Proposal counts pool all seeds. Up counts up-projection edits. The last four columns average the selected edits. Scale is the requested update size, change L2 is the measured norm after rounding, and relative L2 compares that norm with the original matrix. Entries count weights that actually changed, in millions. Every trial used an isolated weight change followed by rollback.")
    if n==68:
        v=pred('G')
        return (f"G predicted {as_pct(v[4])} strict success and {as_pct(v[5])} harm. The measured rates were {as_pct(v[6])} and {as_pct(v[7])}. These rates include all proposals, even the ones the model ranked below the cutoff. An AUROC of 0.5 means chance ranking. Smaller Brier scores indicate smaller probability errors.\n\n"
                "The second table compares forecast and measured effects on 12 hidden interventions for each of 40 subjects. Effect rank is the mean within-subject Spearman correlation with absolute effect, with a subject bootstrap interval. We also measured the change in the target-versus-foil logit gap at layers 5, 11, 17 and 23. MAE is the mean absolute error on signed log-transformed changes. Final rank is the correlation across subjects at layer 23.")
    if n==69:
        return ("The frozen request encoder supplied context. We adapted each base head for eight supervised epochs and collected paired feedback from real Qwen edits on the same 256 training requests per seed. M starts from d1’s pretrained head, N from random initialization. Drift is the L2 change in the tracked head parameters. The counts below describe training feedback, which was separate from the test subjects.\n\n"
                "Each outcome model learned from 768 earlier sparse trials on 128 training requests and 512 feedback trials per seed. It combined the hidden state and original forecasts with 14 controls, 32 group scores, the selected groups and their activation features. D and F share a model. E and G share another that also ranks better edits above worse ones for the same request. H uses this second objective with N. Compare loss within each objective.")
    if n==70:
        return (f"G raised its own score on {revised('G')[0]:.1f} of 400 proposals per seed. The net change was {revised('G')[6]:+.1f} strict successes and {revised('G')[7]:+.1f} harmful edits. Most increases in the score therefore did not produce a new strict success.\n\n"
                "F, G and H could take two additional gradient steps on their forecast, with separate normalized steps of 0.22 for parent controls and group scores. A step was kept only when predicted utility rose. Hidden test answers never guided revision. D and E provide matched unrevised comparisons for F and G. H has no separate unrevised outcome arm. Negative net harm or lost facts means fewer failures.")
    if n==71:
        return (f"With a freely chosen number of edits, G acted on {total('G','free')[0]:.1f} of 400 requests and caused harm on {total('G','free')[2]:.1f}. These totals depend on coverage. Phase 72 fixes the number of edits for a fair comparison.\n\n"
                "For each run, 80 validation requests and 20 clean reversals determined a cutoff. The objective added 2 per strict success and subtracted 1.35 per harmful edit, 0.255 per lost neighbor and 0.06 per edit. Ties favored fewer edits. The same cutoff was then applied to zsRE without tuning.")
    if n==72:
        return ("We selected the highest-ranked 200 of 400 CounterFact requests and 100 of 200 zsRE requests per run. Both panels screened for initial source failures. Each version used seeds 2101, 2107 and 2111 except deterministic C. These are study-specific benchmark subsets. The first table reports outcomes per 100 selected. Subsequent tables include skips at their original scores.\n\n"
                "The CounterFact score compares mean log probabilities for two target strings. A strict CounterFact success requires both prompts to favor the new target, a newly corrected hidden rephrase and zero losses among eight nearby facts. Harm means at least one previously correct neighbor was lost. CF+ measures eight contextual variants separately. On zsRE, strict success requires all source and rephrase tokens correct under teacher forcing, a newly complete rephrase and no lost locality tokens. First token refers to the hidden rephrase.\n\n"
                "The paired 95% intervals use 5,000 resamples of subjects after averaging across seeds. Each subject keeps its locked selection status under both policies. This covers subject variation conditional on these fitted policies. Only G versus H was primary. The exploratory comparisons have no adjustment for multiple testing.")
    if n==73:
        return (f"The first seed was tested with forced edits on 50 CounterFact and 50 MQuAKE requests. We checked whether the first 12 generated tokens began with an accepted answer, ignoring case. MQuAKE uses only the first rewrite. First measures that rewrite. Any counts subjects with at least one multi-hop hit, and total counts hits across {sum(len(r['prompts'])-1 for r in gen[50:])} questions. Prefix matches can include degenerate text.\n\n"
                f"On these 50 CounterFact requests, G passed the strict preference check {paired_open('G')[1]} times. In only {paired_open('G')[4]} of those cases, both generated answers also began with the target. Case 21770 shows a successful switch to the requested counterfactual Toyota. In case 20651 the pairwise test passed, yet the generated rephrase began with the United States instead of India. Case 9359 lost two nearby facts. Targets here are requested substitutions, not claims about the real world.\n\n"
                f"MMLU-Pro used next-letter scoring on ten new questions in each of 14 categories. Three separate CounterFact edits were each tested on the same 140 questions. The original answered {general('')[0]//3} of 140 correctly. The table shows correct answers across 420 paired observations, losses, gains and the percentage point change. The column headings in the next table are CounterFact case IDs. These sampled retention checks use a different protocol from official leaderboard evaluations.\n\n"
                "BoolQ covered all 3,270 validation examples using the original d1 head and the two adapted heads. Versions sharing a head share its result. C bypasses d1. This measures the decision model separately from edited Qwen. "+transfer())
    raise ValueError(n)

def table(rows):
    q=[]
    for i,r in enumerate(rows):
        t='td' if i else 'th'
        q.append('<tr>'+''.join('<'+t+'>'+html.escape(str(x)) for x in r)+'</tr>')
    return '<table>'+''.join(q)+'</table>'
def traces():
    hits=read('transfer_check7.done')['hits']
    lookup={r['index']:r for r in gen}
    for i,d in enumerate(ds[:650]):
        bench='CounterFact' if i<400 else 'zsRE' if i<600 else 'MQuAKE'
        subject=f"{i} · {d['id']} · {d['subject']} · {d['old']} → {d['new']}"
        parts=['<p>Locked proposals · '+' · '.join(f'<a href="runs/milestone7/decisions_{j}.gz">{j}</a>' for j in seeds)+'']
        info=meta[i]
        parts.append(f' · <a href="runs/milestone7/trace_{480+i//20*20}.npz">Trace batch</a> · Offset {i%20} · First-token logit gap {info["actual"][0]-info["actual"][1]:+.2f} · Generated IDs {info["tokens"]}')
        if i<600:
            parts.append(f' · <a href="runs/milestone7/cf_{i//5*5}.gz">Full raw outcome</a></p>')
            r=cf[i] if i<400 else zs[i-400]
            rows=[['Run','Rank','Free','Layer','Scale','Entries','Inputs','Prior layer','Hidden before → after','Lost','Strict','P(strict)','P(harm)']]
            for v,t in r['events'].items():
                arm=d['arms'][v]
                change=t['change'][0]
                b=t['after'];a=r['before']
                if i<400:
                    y=event(a,b);txt=f'{a[1]:+.2f} → {b[1]:+.2f}'
                else:
                    y=zmetric(a,b);txt=f'{mean(a[1]):.2f} → {mean(b[1]):.2f}'
                p=arm.get('forecast')
                rows.append([v,arm['rank'],'yes' if arm['score']>lock['cuts'][v]['cut'] else '–',change['matrix']+' '+str(change['layer']),f"{change['strength']:.3f}",f"{change['entries_changed']:,}",change.get('inputs','–'),arm.get('first_layer','–'),txt,y[2],y[0],as_pct(p[4]) if p else '–',as_pct(p[2]) if p else '–'])
            parts.append('<pre>'+html.escape('\n'.join('  '.join(map(str,r)) for r in rows))+'</pre>')
        else:parts.append('</p>')
        if i in lookup:
            q=lookup[i]
            parts.append('<p>Generated answers · first seed · all policies forced</p>')
            parts.append(table([['Prompt','Original',*names],*[[prompt,q['before'][j],*[q['events'][tag1(k)]['text'][j] for k in names]] for j,prompt in enumerate(q['prompts'])]]))
            parts.append('<p>Accepted answers · '+html.escape(', '.join(q['gold']))+'</p>')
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
    prior=read('pause_60.json')
    ends=[r for r in log if 'end' in r]
    warm=prior['last_sample']
    seconds=sum(t['seconds'] for t in ends)+prior['prior_segment_seconds']
    writes=sum(t['writes'] for t in ends)+warm['io']
    high=max(t['ram'] for t in ends)
    gpu=max(read(t['end']+'.done').get('peak',0) for t in ends)
    rows=[]
    for t in ends:
        if t['end']=='language7':
            rows.append(['language7 · before pause',prior['prior_segment_seconds'],warm['peak'],warm['rests'],'—','—',f"{warm['io']/2**20:.3f}"])
        rows.append([t['end'],t['seconds'],t['peak'],t['rests'],f"{t['ram']/2**20:.2f}",t['swap'],f"{t['writes']/2**20:.3f}"])
    diff=[(a,b) for r in cf[:4] for a,b in zip(r['reference'],r['before'][:10],strict=True)]
    return '\n\n'.join([
        f"**GPU execution** · {spec['preflight']['cuda']['name']}. The recorded stages took about {seconds/3600:.2f} hours including thermal rests, excluding the overnight pause and gaps between jobs. The monitor reached {max(r['peak'] for r in ends)}°C. The largest reported PyTorch allocation was {gpu:,} MiB. This excludes driver and other processes.",
        f"**Memory** · The guard required a 5 GiB cgroup and zero swap allowance. The highest sampled cgroup peak was {high:,} bytes, {high-5*2**30:,} bytes above the configured value. Swap readings at stage ends were zero. RAM readings are cgroup high-water marks and can include earlier stages sharing the same scope.",
        f"**Storage** · Worker write counters sampled about {writes/2**20:.2f} MiB, including the last observation before the interruption. They can miss final writes. They exclude publication of the notebook, report, guard logs and unrelated software. The guard checked a 12 MiB per-worker limit and prior stage totals before starting a new worker. No full model copies or optimizer states were saved.",
        "**Controls** · Workers required at least 7,900 MiB available host memory, 4,800 MiB free GPU memory and a launch temperature at or below 69°C. The guard paced work at 73°C and suspended at 78°C until 69°C. It stopped on missing sensor data. Reference PyTorch kernels handled unavailable optional convolution and recurrent kernels.",
        mdtable(['Stage','Seconds','Peak °C','Rests','RAM MiB','Swap bytes','Sampled MiB'],rows),
        f"**Checkpoint** · The user paused generation after 60 cases. We verified the 12 saved blocks and resumed at MQuAKE ID {prior['next_case_id']}. The first segment uses the saved duration estimate and last sample. A dash means no end reading. The 13,200 edit measurements and earlier training were reused.",
        f"**Scoring** · {sum(t['fast'] for t in cf)} of 400 CounterFact cases used the audited short path after matching the reference on the original and the first edit. Other cases used the reference. We checked baseline restoration after each case and replayed six subjects across eight versions in a separate process. All {replay()} sampled edits reproduced the recorded change and both scores.",
        f"**Batch sensitivity** · An extra baseline check on the first four cases used ten prompts without CF+ alongside the registered 18-prompt batches. The maximum absolute score difference on the shared prompts was {max(abs(a-b) for a,b in diff):.5f}. Exactly {sum((a>0)!=(b>0) for a,b in diff)} of {len(diff)} preferences changed sign. Reported comparisons consistently use the 18-prompt layout.",
        "**Evidence** · [Protocol](runs/milestone7/protocol.json) · [Decision lock](runs/milestone7/freeze7.done) · [Replay](runs/milestone7/replay7.done) · [Generation](runs/milestone7/language7.done) · [MMLU-Pro](runs/milestone7/mmlu7.done) · [zsRE follow-up](runs/milestone7/transfer_check7.done) · [Pause](runs/milestone7/pause_60.json) · [Monitor](runs/milestone7/monitor.jsonl) · [Worker log](runs/milestone7/progress.log)",
        "The next cell preserves the Milestone 7 programs. Earlier modules and the training evidence remain in the project. Run \x60.venv/bin/python -B milestone7_results.py --check\x60 to verify the saved measurements offline."])
def validation():
    setup()
    return ("Milestone 7 verified 16,500 frozen decisions including validation, 2,200 validation outcomes, 13,200 paired test edits, 480 hidden interventions, 48 exact replays, 100 generation cases, 3,360 edited MMLU-Pro responses and 3,270 BoolQ labels.")

def manifest():
    files=list(ROOT.glob('milestone7*.py'))+[p for p in P.rglob('*') if p.is_file()]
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
    def md(text):return new_markdown_cell(text,metadata=dict(dwsp_m7_kind='narrative'))
    def block(k,count):
        out=[new_output('display_data',data={m:t},metadata={}) for m,t in outputs(k)]
        return new_code_cell("from milestone7_results import present\npresent("+repr(k)+")",outputs=out,execution_count=count,metadata={'dwsp_m7_kind':str(k)})
    toc=' · '.join(f'[{n}](#phase-{n})' for n in titles)
    models=mdtable(['ID','Controller'],[[k,spec['versions'][k]] for k in names])
    cells=[md('<a id="m7-index"></a>\n## Milestone 7 results · Can d1 evaluate and revise its own edits?\n\n'+headline()+'\n\n'+target_table()+'\n\n'+models+'\n\n'+checks+'\n\n**Phases** '+toc+' · [Traces](#m7-traces) · [Run log](#m7-resources)')]
    for n in titles:
        cells.extend([md(f'<a id="phase-{n}"></a>\n## Phase {n} · {titles[n]}\n\n'+notes(n)+'\n\n[Milestone 7 index](#m7-index)'),block(n,n-65)])
    cells.extend([md("""<a id="m7-traces"></a>
## Decisions and observed changes

A rank of 200 or less on CounterFact or 100 or less on zsRE means the policy selected this case. Free shows the validation cutoff decision. The A and B probabilities use six decimals. Prior layer shows the initial choice when available. The archive keeps the exact executed controls. We measured every proposal independently. Hidden shows the rephrase preference margin on CounterFact and teacher-forced token accuracy on zsRE. Strict is a binary indicator."""),block('traces',9),md('<a id="m7-resources"></a>\n## Run log and programs'),block('resources',10)])
    code=''.join('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>' for p in sorted(ROOT.glob('milestone7*.py')))
    cells.append(new_code_cell("from pathlib import Path\nimport html\nfrom IPython.display import HTML, display\nfor p in sorted(Path('.').glob('milestone7*.py')):\n    display(HTML('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>'))",outputs=[new_output('display_data',data={'text/html':code})],execution_count=11,metadata={'dwsp_m7_kind':'programs','dwsp_inputs':manifest()}))
    cells.append(md('## Milestone 7 conclusion\n\n'+conclusion()+'\n\n[Milestone 7 index](#m7-index) · [Project contents](#contents)'))
    return cells
def verify_section(book):
    status=validation()
    cells=[c for c in book['cells'] if c['metadata'].get('dwsp_milestone')==7]
    blocks={c['metadata'].get('dwsp_m7_kind'):c for c in cells if c['cell_type']=='code'}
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
        verify_section(mn.extended(mn.read(mn.MASTER),7,'milestone-07','Can d1 evaluate and revise its own edits?',cells))
        mn.append_section(7,'milestone-07','Can d1 evaluate and revise its own edits?',cells)
    if sys.argv[1:] in (['--append'],['--check']):
        print(verify_section(mn.read(mn.MASTER)))
    else:print(validation())
