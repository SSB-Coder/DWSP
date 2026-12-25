"""Milestone 4. Offline analysis from locked decisions, scored outcomes and reload checks."""
import base64,gzip,hashlib,html,io,json,sys,math
from functools import lru_cache
from pathlib import Path
from statistics import mean
from collections import Counter
import numpy as np
from milestone2_results import check,sha,auroc,mdtable,starts,as_pct,interval
import milestone2_results as earlier
ROOT=Path(__file__).resolve().parent
P=ROOT/'runs/milestone4'
M=(Path.home() / 'Models/DWSP-d1-omni-600M-scorer/milestone4')
oldsha='0f1f77f96a87ed2238cd0ff36c08f1b8403cc52399d6643c722dae88431d5b89'
names=dict(A='Previous d1',B='Previous random',C='Fixed layer 0',D='Numerical + trace',E='Activations',F='Add logits',G='Full trace',H='Interventions',I='d1 + feedback',J='Random + feedback')
titles={36:'What Qwen does while answering',37:'Predicting the first token from a partial trace',38:'Which parts of the computation matter?',39:'Learning from real changes to the weights',40:'Do decisions depend on the right trace?',41:'What did the controllers change?',42:'Can d1 anticipate success and harm?',43:'Ten versions on fresh CounterFact requests',44:'Which edits survive a change of wording?',45:'General ability, replay and the verdict'}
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
def checked_trial(a,t):
    check(event(a,t['margins'])[:3]==[t[q] for q in ('strict','harm','lost')],'Training response changed')
    check(t['delta']['entries_changed']>0,'Empty edit')
def training():
    global spec,seeds,panel,clean,meta,causal,blind,forecasts
    spec=read('protocol.json');seeds=spec['seeds']
    check(sha(P/'protocol.json')==read('register.done')['sha'],'Registration')
    meta=[]
    for j,h in enumerate(read('capture4.done')['hashes']):
        path=P/f'trace_{j*20}.npz'
        check(sha(path)==h,'Trace checksum')
        with np.load(path) as z:
            check(z['t'].shape==(20,24,6,32) and z['t'].dtype==np.int8,'Trace layout')
            meta.extend(json.loads(gzip.decompress(z['meta'].tobytes())))
    panel=sum([read(f'linked_{n}.gz') for n in range(0,100,5)],[])
    check([t['index'] for t in panel]==spec['train_panel'],'Panel IDs')
    for r in panel:
        check(r['id']==spec['train'][r['index']] and len(r['trials'])==10,'Train split')
        for t in r['trials']:checked_trial(r['before'],t)
    clean=read('clean.gz')
    check(len(clean)==40 and all(min(t['before'][:2])>0 for t in clean),'Clean examples')
    for t in clean:checked_trial(t['before'],t['trial'])
    check([q['id'] for q in meta]==spec['train']+spec['validation']+spec['cf']+[z[0] for z in spec['zs']]+spec['mq']+[q['id'] for q in clean],'Trace order')
    causal=read('causal.gz');blind=read('blind.gz');forecasts=read('predictions.gz')
    check(sha(P/'predictions.gz')==read('propose4.done')['predictions'] and sha(P/'propose4.done')==read('blind4.done')['commit'],'Blind prediction lock')
    check([t['index'] for t in causal]==spec['train_panel'] and [t['index']-480 for t in blind]==spec['blind_panel'],'Impact panels')
    for t in causal+blind:check(t['id']==meta[t['index']]['id'] and np.shape(t['delta'])==(4,3),'Impact ID')
    check(sha(P/'requests.safetensors')==read('requests4.done')['hash'],'Request tensors')
def setup():
    global ds,lock,cf,zs,adapters,rewards,ablation,log,gen,multi,mmlu,boolean,alltags,val
    earlier.setup();training()
    lock=read('freeze4.done');p=read('propose4.done');run=read('evaluate4.done')
    check(sha(P/'actions.gz')==p['actions'] and p['protocol']==lock['protocol']==sha(P/'protocol.json'),'Proposals changed')
    check(sha(P/'propose4.done')==lock['decision'] and sha(P/'freeze4.done')==run['lock'],'Broken lock')
    ds=read('actions.gz');ablation=p['ablation'];alltags=sum([tags(k) for k in names],[])
    check(len(ds)==420 and p['tags']==alltags and all(list(d['arms'])==alltags for d in ds),'Versions')
    check([d['id'] for d in ds[:320]]==spec['cf']+[x[0] for x in spec['zs']]+spec['mq'],'Test IDs')
    check(len(set(spec['cf']+spec['train']+spec['validation']))==680,'CF split leakage')
    norm=lambda x:' '.join(x['subject'].casefold().split())
    ids=set(map(norm,ds[:320]))
    check(len(ids)==320 and not ids.intersection(map(norm,earlier.ds)),'Overlap with M2')
    past3=read('../milestone3/actions.gz')[:320]
    check(not ids.intersection(map(norm,past3)),'Overlap with M3')
    check(not set(spec['mmlu']).intersection(read('../milestone3/protocol.json')['mmlu']),'M3 MMLU overlap')
    hist=[]
    for folder in ('phase16','milestone1'):hist.extend(read('../'+folder+'/decisions.json'))
    for f in ['counterfact-ranked-20261213T165909Z/counterfact_candidates.jsonl','counterfact-direct-20261213/fresh_counterfact.jsonl','locality-20261214/counterfact_candidates.jsonl']:
        hist.extend(json.loads(x) for x in (P.parent/f).read_text().splitlines())
    for folder in ['train','val','test','zs']:hist.extend(json.loads(p.read_text()) for p in (P.parent/'phase15'/folder).glob('*.json'))
    check(not ids.intersection(map(norm,hist)),'Historical overlap')
    check(len(set(map(norm,hist+earlier.ds)))==1640,'Historical list')
    check(not set(spec['mmlu']) & set(earlier.spec['mmlu']),'Prior MMLU-Pro overlap')
    check(len({d['id'] for d in ds[320:]})==80,'Validation subject pairing')
    adapters={k:v for f in ['fit41','fit42','fit43','online4'] for k,v in read(f+'.done')['checkpoints'].items()}
    check(len(adapters)==24,'Adapters missing')
    for q in adapters.values():check(sha(q['path'])==q['hash'],'Adaptation '+q['path'])
    for f,h in spec['hashes'].items():check(sha(ROOT/'data'/f)==h,'Source '+f)
    rewards=[]
    for s in seeds:
        rows=read(f'reward_{s}.gz')['events']
        for k in 'IJ':
            r=[t for t in rows if t['model']==k]
            check([t['index'] for t in r]==spec['online_panel'],'Online subject list')
            for t in r:checked_trial(t['before'],t)
        rewards+=rows
    val=sum([read(f'validation_{j}.gz') for j in range(0,100,4)],[])
    check(len(val)==100 and [r['id'] for r in val]==[r['id'] for r in ds[320:]],'Development alignment')
    records=[]
    for n in range(0,300,5):
        f=f'cf_{n}.gz'
        check(sha(P/f)==run['files'][n//5],'Evaluation checksum '+f)
        records.extend(read(f))
    cf,zs=records[:200],records[200:]
    check([r['id'] for r in records]==[r['id'] for r in ds[:300]],'Benchmark order')
    for i,r in enumerate(records+val):
        check(list(r['events'])==alltags,'Missing measurements')
        for tag,t in r['events'].items():
            a=ds[i if i<300 else i+20]['arms'][tag]
            d=t['change'][0]
            check(d['layer']==a['layers'][0] and (d['matrix']=='up')==a['up'] and d['entries_changed']>0,'Wrong matrix')
            if i>=300:check(event(r['before'],t['after'])[:3]==[t[k] for k in ('strict','harm','lost')],'Validation score')
            if i<200:check(len(t['after'])==len(r['before'])==18,'CF+ coverage')
    for v in alltags:
        for start,end in [(0,200),(200,300)]:
            actions=[d['arms'][v] for d in ds[start:end]]
            check([a['rank'] for a in sorted(actions,key=lambda a:-a['score'])]==list(range(1,len(actions)+1)),'Rank changed')
        options=[(ds[320+i]['arms'][v]['score'],2*t['events'][v]['strict']-t['events'][v]['harm']-.18*t['events'][v]['lost']-.06) for i,t in enumerate(val)]
        cut=lock['cuts'][v]['cut']
        check(abs(sum(q for s,q in options if s>cut)-lock['cuts'][v]['reward'])<1e-6,'Threshold reward')
    gen=sum([read(f'gen_{j}.gz') for j in range(0,70,5)],[])
    check([t['index'] for t in gen]==spec['forced']+list(range(300,320)) and all(t['id']==ds[t['index']]['id'] for t in gen),'Generation coverage')
    multi=gen[50:]
    mmlu=read('mmlu4.done');boolean=read('boolq.gz')
    check(sorted(mmlu['ids'])==sorted(spec['mmlu']) and len(set(mmlu['ids']))==70 and set(map(int,mmlu['events']))==set(spec['general']),'MMLU-Pro split')
    check(sorted(boolean['ids'])==list(range(3270)),'BoolQ coverage')
    check({v:sum((x>=.5)==y for x,y in zip(p,boolean['gold'],strict=True)) for v,p in boolean['scores'].items()}==read('bool4.done')['right'],'BoolQ score')
    log=[json.loads(t) for t in (P/'monitor.jsonl').read_text().splitlines() if '"end"' in t]
    for t in log:
        check(int(t['scope']['memory.max'])==5*2**30 and t['scope']['memory.swap.max']=='0','Guard')
    check(set('register pilot4 capture4 requests4 interventions4 linked4 fit41 fit42 fit43 online4 propose4 freeze4 blind4 evaluate4 language4 mmlu4 bool4 replay4'.split())<={t['end'] for t in log if t['code']==0},'Missing stage')
    check(all(len(r['events'])==10 for r in gen) and len(mmlu['events'])==3 and all(len(v)==10 for v in mmlu['events'].values()),'Transfer coverage')
    check(all(len(r['shuffled'])==3 for r in (cf[i] for i in spec['forced'])),'Trace ablation coverage')
    values.cache_clear()
    gaps.cache_clear()



@lru_cache(None)
def values(tag,mode='selected',z=False):
    rows=[]
    for i,r in enumerate(zs if z else cf):
        a=ds[i+200 if z else i]['arms'][tag]
        take={'selected':a['rank']<=(50 if z else 100),'free':a['score']>lock['cuts'][tag]['cut'],'forced':True,'base':False}[mode]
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
    rng=np.random.default_rng(360045)
    draws=rng.integers(0,len(v),(5000,len(v)))
    sample=v[draws].sum(1)
    return np.stack([v.sum(0),*np.quantile(sample,[.025,.975],axis=0)],1)
def ci(q):return f'{q[0]:+.1f} [{q[1]:+.1f}, {q[2]:+.1f}]'
def prediction(v):
    y=values(v,'forced')
    est=np.asarray([r['arms'][v]['forecast'] for r in ds[:200]])
    target=np.stack([y[:,1],y[:,2]],1)
    p=est[:,[4,2]]
    return [*[auroc(target[:,k],p[:,k]) for k in range(2)],*((p-target)**2).mean(0),*p.mean(0),*target.mean(0)]
def pred(k):
    return np.nanmean([prediction(v) for v in tags(k)],0)
def layers(k):
    return [a['arms'][v]['layers'][0] for v in tags(k) for a in ds[:200]]
def changes(k):
    controls=[a['arms'][v] for v in tags(k) for a in ds[:200]]
    edits=[r['events'][v]['change'][0] for v in tags(k) for j,r in enumerate(cf) if ds[j]['arms'][v]['rank']<=100]
    return [name(k),len(controls),sum(c['up'] for c in controls),layers(k).count(0),len(set(layers(k))),f"{mean(e['delta_l2'] for e in edits):.3f}",f"{mean(e['entries_changed'] for e in edits)/1e6:.2f}"]
def cfgen(k):
    result=[]
    for group in [gen[:50],multi]:
        answers=[(r['events'][tag1(k)]['text'] if k else r['before']) for r in group]
        result.append(sum(starts(ans[0],[ds[r['index']]['new']]) for r,ans in zip(group,answers)))
        if len(group)==50:result.append(sum(starts(ans[1],r['gold']) for r,ans in zip(group,answers)))
        else:
            ok=[[starts(t,r['gold']) for t in ans[1:]] for r,ans in zip(group,answers)]
            result.extend([sum(any(v) for v in ok),sum(map(sum,ok))])
    return result
def general(k):
    base=np.array(mmlu['gold'])==mmlu['before']
    after=np.array([r[tag1(k)] if k else mmlu['before'] for r in mmlu['events'].values()])==mmlu['gold']
    check(after.shape==(3,70),'Capability coverage')
    return [int(after.sum()),100*(after.mean()-base.mean()),int((base&~after).sum()),int((~base&after).sum()),int((base&~after).any(0).sum())]
def boolacc(k):
    if k in ('C','D'):return 'N/A'
    return read('bool4.done')['right'][tag1(k) if k else 'base']
def replay():
    checks=read('replay4.done')['checks']
    check(len(checks)==60 and len({(t['index'],t['tag']) for t in checks})==60,'Replay count')
    return sum(all(t[k] for k in ['before','after','change']) for t in checks)

def partial(k):
    y=np.array([q['actual'][0]>q['actual'][1] for q in meta[480:680]],int)
    flip=np.array(forecasts['swap'],bool)
    def one(v,n):
        if v:
            p=np.array(forecasts['partial'][v][str(n)])
            rev=np.array(forecasts['reverse'][v][str(n)])
        else:
            p=np.array([t['lens'][n-1] for t in meta[480:680]])
            rev=-p
        return [auroc(np.where(flip,1-y,y),np.where(flip,rev,p)),auroc(y,p),np.mean((p>(.5 if v else 0))==y)]
    return np.mean([[one(v,n) for n in (6,12,18,23)] for v in (tags(k) if k else [''])],0)
def rank(a):
    a=np.array(a).flatten()
    return (a[:,None]>a).sum(1)+.5*(a[:,None]==a).sum(1)
def corr(a,b):
    x=rank(a);y=rank(b)
    return np.corrcoef(x,y)[0,1] if x.std()*y.std()>0 else 0.
def rho(k):
    a=np.mean([[corr(p,np.abs(r['delta'])) for p,r in zip(forecasts['impact'][v],blind,strict=True)] for v in tags(k)],0)
    return [a.mean(),*np.quantile(np.random.default_rng(360045).choice(a,(5000,len(a))).mean(1),[.025,.975])]
def post(k):
    out=[]
    for v in tags(k):
        diff=np.array([np.subtract(cf[i]['events'][v]['trajectory'],cf[i]['initial']) for i in spec['blind_panel']])
        actual=np.sign(diff)*np.log1p(abs(diff))
        p=np.array(forecasts['post'][v])
        out.append([np.abs(p-actual).mean(),np.abs(actual).mean(),corr(p[:,-1],actual[:,-1])])
    return np.mean(out,0)
def disturbed(shuffle):
    return np.mean([[event(cf[i]['before'],cf[i]['shuffled' if shuffle else 'events'][v]['after'])[:3] for i in spec['forced']] for v in tags('I')],0).sum(0)
def frontier(k):
    out=[]
    for v in tags(k):
        order=np.argsort([a['arms'][v]['rank'] for a in ds[:200]])
        sums=values(v,'forced')[order,:4].cumsum(0)
        out.append(sums[sums[:,2]<=10][-1])
    return np.mean(out,0)
def targets():
    s,h=total('I')[1:3];z=total('I',z=True)[1]
    pp=general('I')[1]
    sa,ha=pred('I')[:2]
    gap=gaps('I','J')[0]
    lost=total('I')[3];auc=partial('I')[-1,0];r=rho('I')[0]
    return [['Strict / 100','≥ 40',f'{s:.1f}',s>=40],['Harmful / 100','≤ 10',f'{h:.1f}',h<=10],
      ['Neighbors lost','≤ 15',f'{lost:.1f}',lost<=15],['Partial AUROC at 23 layers','≥ 0.80',f'{auc:.3f}',auc>=.8],
      ['Intervention rank correlation','≥ 0.50',f'{r:.3f}',r>=.5],
      ['Strict AUROC','≥ 0.75',f'{sa:.3f}',sa>=.75],['Harm AUROC','≥ 0.80',f'{ha:.3f}',ha>=.8],
      ['zsRE strict / 50','≥ 15',f'{z:.1f}',z>=15],['MMLU-Pro change','≥ −1 pp',f'{pp:+.2f} pp',pp>=-1],
      ['I minus J strict','95% lower bound > 0',ci(gap),gap[1]>0]]
def target_table():
    return mdtable(['I · primary version','Target','Measured','Result'],[[*t[:3],'Met' if t[-1] else 'Missed'] for t in targets()])
def write_counts():
    return [sum(r.get(k,0) for r in log)/2**20 for k in ['worker_writes','scope_writes','device_writes']]+[sum(max(r.get('worker_writes',0),r.get('scope_writes',0)) for r in log)/2**20]
def validation():
    setup()
    for k in names:
        for mode in ('selected','forced','free'):
            for z in (True,False):avg(k,mode,z)
        cfgen(k);general(k)
    return f'Milestone 4 verified {len(alltags)*300:,} isolated CounterFact and zsRE measurements from 300 subjects, {len(val)*len(alltags)} validation measurements, 70 generation cases per version and {replay()}/60 exact reload checks.'

def cross(i,j):
    out=[]
    for seed in seeds:
        a=values(i+str(seed if i!='C' else 2101))[:,0]
        b=values(j+str(seed if j!='C' else 2101),'forced')[:,1:4]
        out.append(a[:,None]*b)
    return np.mean(out,axis=0)
def swap_summary():
    lines=[]
    for i in 'IJCA':
        for j in 'IJ':
            q=cross(i,j)
            lines.append([i,j,*[f'{x:.1f}' for x in q.sum(0)]])
    return mdtable(['Select','Apply','Strict','Harmful','Lost'],lines)

captions={36:'Qwen’s first-token preference through 24 layers',37:'Predicting the answer from an incomplete forward pass',38:'Measured effects of 480 unseen interventions',39:'What changed when edit strength increased?',40:'Input sensitivity of the feedback-trained d1 controller',41:'Layer choices and the size of the weight changes',42:'Do forecasts separate successes and damage?',43:'CounterFact at the same budget of 100 edits',44:'Transfer to new wording and generated answers',45:'Effects on general questions and the decision head'}
teal='#00796e';rust='#b64b24';blue='#466ca7';ink='#18344a';gold='#ad851f'
def plot(n):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
      'axes.edgecolor':'#abc0c7','axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.titleweight':'bold','axes.titlepad':12})
    one=False
    if n==43:
        fig,panels=plt.subplots(2,2,figsize=(12.3,10.2),layout='constrained')
        ax=panels[0]
    else:fig,ax=plt.subplots(1,1 if one else 2,figsize=(12.5,5.2 if n<43 else 5.6),layout='constrained')
    def bar(a,x,labels,heading,col,fmt='%.1f',fixed=None):
        y=np.arange(len(labels))
        bars=a.barh(y,x,height=.58,color=col)
        a.set_yticks(y,labels)
        a.invert_yaxis()
        a.tick_params(axis='y',length=0)
        a.set_axisbelow(True);a.grid(axis='x',alpha=.19)
        if n!=43:a.bar_label(bars,fmt=fmt,padding=4)
        else:
            for i,v in enumerate(x):
                a.text(.98,i,f'{v:.1f}',ha='right',va='center',transform=a.get_yaxis_transform(),fontweight='bold')
        mx=max(1,max(x))
        a.set_xlim(min(0,min(x)*1.45-.01),fixed or mx*1.25+.05)
        a.set_title(heading,loc='left',fontsize=11)
    labels=[name(k) for k in names]
    if n==36:
        arr=np.array([r['lens'] for r in meta[480:680]])
        x=np.arange(24)
        lo,mid,hi=np.quantile(arr,[.1,.5,.9],0)
        ax[0].fill_between(x,lo,hi,color=blue,alpha=.16,label='10th to 90th percentile')
        ax[0].plot(x,mid,color=blue,label='Median of 200 requests')
        ax[0].axhline(0,ls='--',color=ink,lw=1)
        ax[0].set(xlabel='Layer index',ylabel='Requested minus original logit')
        ax[0].legend(frameon=False,loc='best')
        idx=spec['blind_panel'][0]
        with np.load(P/f'trace_{480+idx//20*20}.npz') as z:
            data=z['t'][idx%20,:,:,18].T.astype(float)*56/127
        scale=max(1,abs(data).max())
        im=ax[1].imshow(data,vmin=-scale,vmax=scale,cmap='RdBu',aspect='auto')
        ax[1].set_yticks(range(6),['Subject','Prompt','Token 1','Token 2','Token 3','Token 4'])
        ax[1].set_xlabel('Layer index')
        ax[1].set_title(f"CounterFact #{ds[idx]['id']} · quantized logit gap",fontsize=11)
        fig.colorbar(im,ax=ax[1],shrink=.75)
    if n==37:
        for j in range(2):
            for k,color in zip('DEFGHIJ',[ink,gold,'#71528f',blue,'#72954d',teal,rust]):
                ax[j].plot([6,12,18,23],partial(k)[:,j],marker='o',ms=4,lw=2 if k in 'IJ' else 1,color=color,label=k)
            ax[j].plot([6,12,18,23],partial('')[:,j],ls='--',color='black',label='Lens')
            ax[j].set_xticks([6,12,18,23]);ax[j].set_ylim(0,1.06)
            ax[j].axhline(.5,ls='--',lw=1,color=ink)
            ax[j].set(xlabel='Number of layers observed',ylabel='AUROC')
            ax[j].set_title(['Balanced orientation','Requested token always first'][j])
            ax[j].legend(frameon=False,ncol=4,fontsize=8,loc='lower center',columnspacing=1)
    if n==38:
        x=np.abs([r['delta'] for r in blind])
        for j,label in enumerate(['MLP group','Mixer','Subject restoration']):
            ax[0].plot(range(4),x[:,:,j].mean(0),marker='o',label=label,color=[gold,blue,teal][j])
        ax[0].legend(frameon=False);ax[0].set_xticks(range(4),['0–5','6–11','12–17','18–23'])
        ax[0].set(xlabel='Layer group',ylabel='Mean absolute change in logit gap')
        for j,k in enumerate('HIJ'):
            mid,lo,hi=rho(k)
            ax[1].errorbar(mid,j,xerr=[[mid-lo],[hi-mid]],fmt='o',capsize=5,color=[blue,teal,rust][j])
        ax[1].set_yticks(range(3),list('HIJ'));ax[1].set(xlim=(-.1,1),ylim=(-.6,2.6))
        ax[1].axvline(0,color=ink,lw=1);ax[1].axvline(.5,color=ink,ls='--',lw=1)
        ax[1].set_xlabel('Within-subject rank correlation · 95% interval')
    if n==39:
        for j,kind in enumerate(['strict','harm']):
            for z,label in enumerate(['Lower dose','Higher dose']):
                freq=[100*mean(r['trials'][2*b+z][kind] for r in panel) for b in range(5)]
                ax[j].bar(np.arange(5)+.36*(z-.5),freq,.34,label=label,color=[blue,[teal,rust][j]][z])
            ax[j].set_xticks(range(5),['0','1–4','5–12','13–23','Up 0–8'])
            ax[j].set_title(['Strict successes','Harmful edits'][j]);ax[j].legend(frameon=False)
            ax[j].set(xlabel='Matrix and layer group',ylabel='Percent of 100 subjects')
            ax[j].set_ylim(0,ax[j].get_ylim()[1]*1.3)
    if n==40:
        for j,key in enumerate(['selection','layer']):
            labs=list(ablation[tag1('I')])
            bar(ax[j],[mean(ablation[v][q][key] for v in tags('I')) for q in labs],labs,['Changed edit or skip decision','Changed layer choice'][j],[blue,teal][j])
            ax[j].set_xlabel('Subjects out of 200 · mean of three seeds')
    if n==41:
        a=np.array([[layers(k).count(i)/len(layers(k)) for i in range(24)] for k in names])
        im=ax[0].imshow(a,aspect='auto',cmap='Blues',vmin=0,vmax=1)
        ax[0].set_yticks(range(10),labels);ax[0].set_xticks(range(0,24,2))
        ax[0].set_xlabel('Layer index · share of proposals')
        fig.colorbar(im,ax=ax[0],orientation='horizontal',shrink=.7,pad=.15)
        bar(ax[1],[float(changes(k)[-1]) for k in names],list(names),'Million entries changed per selected edit',blue,'%.2f')
    if n==42:
        for j in range(2):
            keys=[k for k in names if k!='C']
            bar(ax[j],[pred(k)[j] for k in keys],[name(k) for k in keys],['Strict success · AUROC','Any neighbor lost · AUROC'][j],[teal,rust][j],'%.3f',1.14)
            ax[j].axvline(.5,color=ink,ls='--',lw=1)
    if n==43:
        for j,head in enumerate(['Strict successes','Harmful edits']):
            bar(ax[j],[total(k)[j+1] for k in names],[name(k) for k in names],head,[teal,rust][j],fixed=1.28*max(1,max(values(v)[:,j+1].sum() for v in alltags)))
            for y,k in enumerate(names):
                x=[values(v)[:,j+1].sum() for v in tags(k)]
                ax[j].scatter(x,y+(np.arange(len(x))-(len(x)-1)/2)*.13,s=21,zorder=5,color=ink,edgecolor='white',linewidth=.5)
            ax[j].set_xlabel('Mean per 100 edits · dots show individual runs')
        for a,k in zip(panels[1],'IJ'):
            x=[]
            for v in tags(k):
                for i,r in enumerate(cf):
                    if ds[i]['arms'][v]['rank']<=100:
                        t=r['events'][v]
                        x.append([r['before'][1],t['after'][1],*values(v)[i,1:3]])
            x=np.asarray(x)
            lo,hi=min(-1,x[:,:2].min()-1),max(1,x[:,:2].max()+1)
            a.plot([lo,hi],[lo,hi],'--',color='#909caa',lw=1)
            a.axhline(0,color=ink,lw=.8);a.axvline(0,color=ink,lw=.8)
            for mask,col,label in [(x[:,2]+x[:,3]==0,'#9ba8b1','Other'),(x[:,2]>0,teal,'Strict'),(x[:,3]>0,rust,'Harmful')]:
                a.scatter(*x[mask,:2].T,s=17,alpha=.75,color=col,edgecolor='none',label=label)
            a.set(xlabel='Hidden margin before',ylabel='Hidden margin after',xlim=(lo,hi),ylim=(lo,hi))
            a.set_title(name(k)+' · selected edits',loc='left',fontsize=11)
            a.legend(frameon=False,ncol=3,fontsize=8,loc='lower right')
    if n==44:
        bar(ax[0],[total(k,z=True)[1] for k in names],labels,'zsRE · strict successes per 50',teal)
        bar(ax[1],[cfgen(k)[1] for k in names],labels,'CounterFact · generated rephrase hits per 50',blue,'%d')
    if n==45:
        bar(ax[0],[general(k)[1] for k in names],labels,'MMLU-Pro · percentage point change',blue,'%+.2f')
        keys=['']+[k for k in names if k not in 'CD']
        bar(ax[1],[100*boolacc(k)/3270 for k in keys],['Base']+[name(k) for k in keys[1:]],'BoolQ · accuracy (%)',teal,'%.1f',111)
    fig.suptitle(captions[n],fontsize=15,fontweight='bold')
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=125,bbox_inches='tight',pad_inches=.17)
    plt.close(fig)
    return buf.getvalue()


def feedback_table():
    rows=[]
    for k in 'IJ':
        for s in seeds:
            t=[q for q in read(f'reward_{s}.gz')['events'] if q['model']==k]
            rows.append([k,s,len(t),sum(q['strict'] for q in t),sum(q['harm'] for q in t),sum(q['action']['up'] for q in t),f"{mean(q['feedback'] for q in t):+.3f}"])
    return rows
def action_examples():
    rows=[]
    for idx in (1,2):
        for i,a in enumerate(values('I2101')):
            if a[0] and a[idx]:
                t=cf[i]['events']['I2101'];q=t['change'][0];act=ds[i]['arms']['I2101']
                rows.append([ds[i]['subject'],ds[i]['id'],'Strict' if idx==1 else 'Harm',str(q['layer'])+' '+q['matrix'],
                    f"{q['strength']:.3f}",f"{q['entries_changed']:,}",f"{cf[i]['before'][1]:+.2f} → {t['after'][1]:+.2f}",int(a[3]),as_pct(act['forecast'][4]),as_pct(act['forecast'][2])])
                break
    return rows

def tab(n):
    if n==36:
        rows=[]
        for label,i,j in [('Train',0,400),('Validation',400,480),('CounterFact',480,680),('zsRE',680,780),('MQuAKE',780,800),('Clean controls',800,840)]:
            g=meta[i:j]
            rows.append([label,len(g),sum(t['greedy_match'] for t in g),as_pct(mean(q['relative'] for q in g)),f"{max(t['parity'] for t in g):.4g}",sum(t['actual'][0]>t['actual'][1] for t in g)])
        return mdtable(['Panel','Traces','Greedy matches','Mean relative error','Max logit error','Prefer new token'],rows)
    if n==37:
        return mdtable(['Controller','6 layers','12 layers','18 layers','23 layers','Original order at 23','Accuracy at 23'],[[name(k) if k else 'Direct lens (exploratory)',*[f'{q:.3f}' for q in partial(k)[:,0]],f'{partial(k)[-1,1]:.3f}',as_pct(partial(k)[-1,2])] for k in [*'DEFGHIJ','']])
    if n==38:
        return mdtable(['Controller','Impact rank [95%]','Post-edit error','Zero-change error','Final change rank'],[[name(k),f'{rho(k)[0]:.3f} [{rho(k)[1]:.3f}, {rho(k)[2]:.3f}]',*[f'{q:.3f}' for q in post(k)]] for k in 'HIJ'])
    if n==39:
        return mdtable(['Dose','Trials','Strict','Harmful','Lost','Mean relative L2'],[[label,len(g),*[sum(t[k] for t in g) for k in ('strict','harm','lost')],as_pct(mean(t['delta']['relative_l2'] for t in g))] for j,label in enumerate(['Lower','Higher']) for g in [[t for r in panel for t in r['trials'][j::2]]]])+'\n\n'+mdtable(['Arm','Seed','Feedback trials','Strict','Harmful','Up projection','Mean reward'],feedback_table())
    if n==40:
        return mdtable(['Change to input','Layer changes','Selection changes','Mean dose control shift'],[[label,*[f"{mean(ablation[v][label][m] for v in tags('I')):.3f}" for m in ('layer','selection','strength')]] for label in ablation[tag1('I')]])+'\n\n'+mdtable(['Forced on same 50 subjects','Strict','Harmful','Lost'],[[label,*[f'{x:.1f}' for x in disturbed(j)]] for j,label in enumerate(['Intact','Wrong subject trace'])])
    if n==41:
        return mdtable(['Model','Proposals','Up','Layer 0','Distinct layers','Mean Δ L2','Mean entries (M)'],[changes(k) for k in names])+'\n\n'+mdtable(['Subject','ID','Outcome','Matrix','Scale','Entries','Rephrase gap','Lost','P(strict)','P(harm)'],action_examples())
    if n==42:
        return mdtable(['Model','Strict AUC','Harm AUC','Strict Brier','Harm Brier','Est. strict','Est. harm','Actual strict','Actual harm'],[[name(k),*[f'{x:.3f}' for x in pred(k)]] for k in names if k!='C'])
    if n==43:
        return '\n\n'.join(['### Top 100 per version',summary(),
            mdtable(['Unedited','Edits','Strict','Harmful','Lost','Source','Rephrase','Nearby','CF+'],[['Qwen',*line('I','base')[1:]]]),
            mdtable(['Paired difference','Strict [95%]','Harmful [95%]','Lost [95%]'],[['I minus '+k,*[ci(t) for t in gaps('I',k)]] for k in 'JACGH']),
            '### All proposals applied independently',summary('forced'),'### Validation cutoffs',summary('free'),
            mdtable(['Validation','Already correct edited /20','All requests edited /100'],[[name(k),f"{mean(lock['cuts'][v]['clean_edits'] for v in tags(k)):.1f}",f"{mean(lock['cuts'][v]['kept'] for v in tags(k)):.1f}"] for k in names]),
            mdtable(['Observed ≤10 harmful','Edits','Strict','Harmful','Lost'],[[name(k),*[f'{x:.1f}' for x in frontier(k)]] for k in names]),
            '### Selection and construction exchanged',swap_summary(),'### Results by seed',
            mdtable(['Seed','Edits','Strict','Harmful','Lost'],[[v,*map(int,values(v)[:,:4].sum(0))] for v in alltags])])
    if n==44:
        return summary(z=True)+'\n\n'+mdtable(['Unedited','Edits','Strict','Harmful','Lost','Source','Rephrase','Locality','Hidden first token'],[['Qwen',*line('I','base',True)[1:]]])+'\n\n'+mdtable(['Greedy','CF source /50','CF rephrase /50','MQuAKE source /20','Any chain /20','Questions /60'],[[name(k) if k else 'Original',*cfgen(k)] for k in ['',*names]])
    return mdtable(['Model','MMLU-Pro /210','Δ pp','Lost','Gained','Unique losses','BoolQ /3270'],[[name(k) if k else 'Original',general(k)[0],f'{general(k)[1]:+.2f}',*general(k)[2:],boolacc(k)] for k in ['',*names]])+'\n\n'+target_table()
def lead():
    s,h=total('I')[1:3]
    return f"Given Qwen’s internal traces, d1 achieved {s:.1f} strict successes per 100 selected edits and damaged neighboring facts in {h:.1f}. Its matched random-head control achieved {total('J')[1]:.1f} strict successes. The paired difference was {ci(gaps('I','J')[0])}."
def headline():
    return lead()+" The interval includes zero. These results leave the benefit of decision-head pretraining uncertain. Counts average three training seeds on the same 200 CounterFact subjects. Brackets give a paired 95% bootstrap interval. Each weight change was temporary. The benchmark tests a requested factual change, which may be counterfactual."
def conclusion():
    return headline()+f" The fixed layer-zero control gave {total('C')[1]:.1f} strict successes and {total('C')[2]:.1f} harmful edits. Prior d1 gave {total('A')[1]:.1f} and {total('A')[2]:.1f}. I caused {ci(gaps('I','A')[1])} more harmful edits than prior d1. E, which received activation summaries, achieved {total('E')[1]:.1f} strict successes and {total('E')[2]:.1f} harmful edits. Adding more trace features did not reliably help.\n\nWith the same 50 forced requests, replacing the trace with another subject’s changed mean strict successes from {disturbed(False)[0]:.1f} to {disturbed(True)[0]:.1f}. This diagnostic offers no evidence that the correct trace improved edits. Version I met {sum(bool(t[3]) for t in targets())} of 10 targets. It predicted some of Qwen’s behavior, yet it often missed which edits would harm nearby facts. The editor still relies on target gradients, reference prompts and a fixed weight-update procedure. These data do not establish general model improvement or unrestricted weight programming."

def notes(n):
    if n==36:
        return f"""For each prompt we recorded the subject end, prompt end and up to four generated tokens. A short completion repeats its last slot. Each layer has 32 values per position summarizing activations, attention or recurrent mixing, target logits and weighted channel groups. The lens applies Qwen’s final normalization and output weights at each layer. Intermediate readings are diagnostic. The pilot used 20 training cases.

An exact equality check stopped collection after 40 saved traces. We resumed at the next batch, checked the relative norm discrepancy (maximum {max(t.get('norm_err',0.) for t in meta):.6f}) and used the actual normalized state for the final layer. The greedy check compares cached generation with full-sequence replay. They disagreed in {sum(not t['greedy_match'] for t in meta)} of 840 traces. The logit check compares two ways to project the replay state. The heatmap shows the first preselected intervention subject."""
    if n==37:
        y=[q['actual'][0]>q['actual'][1] for q in meta[480:680]]
        return f"""Given the subject and relation marker and the two prompt slots through the indicated depth, the controller predicts which of two first tokens Qwen favors at the final layer. We zero all 52 older features and generated positions. Traces come from a causal replay. The deepest partial trace ends one layer early.

Only {sum(y)} of 200 favor the requested token. There were three positives among 400 training subjects. We taught both candidate orders. At test we exchange candidate logits and negate their differences for 100 randomly chosen subjects, then flip those labels. E has no candidate logits. Check original-order AUROC and the majority accuracy of {as_pct(max(mean(y),1-mean(y)))} to judge whether predictions distinguish cases. A tie counts toward the old token. The intermediate Qwen logit gap alone achieves {partial('')[-1,0]:.3f} balanced AUROC at 23 layers. This exploratory comparison helps explain why the late prediction task can be easy."""
    if n==38:
        return """We intervened at one layer per quarter of the network. We separately removed the strongest MLP channel group, suppressed the mixer at the prompt end, or restored a clean subject state after corrupting its embedding. H, I and J learned on 1,200 training interventions. We locked their predictions before measuring the 480 tests. The score ranks 12 absolute effects within each subject, averages across seeds and resamples 40 subjects. Constant vectors get zero correlation.

I’s mean correlation clears the 0.50 point target, but its interval extends below 0.50 and J has a higher point estimate. The separate post-edit forecast predicts the change in logit gap after an actual weight edit at depths 6, 12, 18 and 24. Error is mean absolute error after a signed log transform. Final change rank is the mean across seeds of rank correlation at depth 24."""
    if n==39:
        return """We paired edits with the same layer, matrix and controls except strength on 100 training subjects. We learned from 1,000 new edits with before and after trajectories, 4,176 historical trials and 20 clean controls. Each new supervised model trained for nine epochs. I and J then received 64 fresh rewards per seed on training subjects. J starts with a random decision head and shares the pretrained request encoder. A and B reuse Milestone 3 checkpoints. C uses the original margin to rank a fixed update at layer zero. Higher strength produced three extra strict successes and 99 more harmful edits in training."""
    if n==40:
        return """Each intervention changes only the indicated inputs to I. A selection change counts both entries and exits in the top 100. The wrong-subject check rotates full traces by 51 positions while retaining the request and original features. We applied those additional proposals on 50 preselected subjects. Input sensitivity alone cannot show whether a trace improves the edits."""
    if n==41:
        return """A decision ranks 24 layers and predicts the matrix, strength, channel gates, density and blending controls. Two revisions use the model’s own outcome estimates. The executor uses Qwen gradients and reference prompts to construct a low-rank update. Counts of changed entries and norms describe selected edits. The layer plot covers all proposals. Examples are the first selected success and first damage case available for I at seed 2101."""
    if n==42:
        return """Forecasts were saved before testing. We scored every proposed edit to avoid measuring prediction quality only on selected cases. AUROC measures ranking, with chance at 0.5. The Brier score measures squared probability error, where smaller is better. C has no learned forecast. The harm AUROC for I is only 0.561. Ranking the size of a short activation intervention and predicting damage to related facts are different tasks."""
    if n==43:
        return """Each controller selects 100 of the same 200 fresh CounterFact requests. A strict success requires preference for the requested answer on the source, a newly successful hidden wording and no previously correct neighbor lost out of eight. Harm counts edits that lost at least one. Lost counts the neighboring answers. Source, rephrase, neighbor and CounterFact+ percentages cover all 200 requests, retaining the baseline when skipped. CounterFact+ uses eight prefixed neighbors.

One request switched to a positive source margin between screening and batched scoring. We kept the preselected panel and used the measured pre-edit scores. The primary comparison is I minus J. We resample subjects 5,000 times after averaging seeds. Secondary comparisons are exploratory. Validation uses 80 requests and 20 already-correct reversed requests. The calibrated I threshold still edited a mean of 16 of those 20 controls. The observed harm frontier uses test outcomes retrospectively. It cannot serve as a deployable threshold. Exchanging selection and construction reuses measured proposals from the same seed."""
    if n==44:
        return """Each controller selected 50 of 100 fresh zsRE requests. Strict requires complete teacher-forced source and newly complete rephrase tokens without losing a previously correct locality token. I had zero strict zsRE successes in each seed. The lower table measures greedy output on 50 fixed CounterFact subjects and 20 MQuAKE single-edit cases at seed 2101. A hit starts with the answer or an accepted alias in up to 12 generated tokens. On this panel I generated the requested answer on 7 of 50 source prompts and 2 of 50 rephrases. All ten versions missed all 60 MQuAKE follow-up questions. These are study-specific tests on real benchmark subsets, separate from official leaderboard scores."""
    return f"""We scored the same 70 MMLU-Pro questions across 14 subjects under three separate edits per controller, using seed 2101. Each edit was restored before the next one. The 210 responses share questions. I retained every correct MMLU-Pro answer on these three edits. The sample is too small to rule out damage elsewhere. BoolQ covers all 3,270 validation examples for the applicable d1 heads. C and D bypass d1. In a separate process {replay()}/60 sampled edits reproduced the original scores, edited scores and change statistics exactly. The test does not measure accumulated edits or long-term retention."""

def table(rows):
    q=[]
    for i,r in enumerate(rows):
        t='td' if i else 'th'
        q.append('<tr>'+''.join('<'+t+'>'+html.escape(str(x))+'</'+t+'>' for x in r)+'</tr>')
    return '<table>'+''.join(q)+'</table>'
def traces():
    lookup={r['index']:r for r in gen}
    for i,d in enumerate(ds[:320]):
        bench='CounterFact' if i<200 else 'zsRE' if i<300 else 'MQuAKE'
        subject=f"{i} · {d['id']} · {d['subject']} · {d['old']} → {d['new']}"
        parts=['<p><a href="runs/milestone4/actions.gz">All locked proposals</a>']
        info=meta[480+i]
        parts.append(f' · <a href="runs/milestone4/trace_{480+i//20*20}.npz">Trace batch</a> · Offset {i%20} · First-token logit gap {info["actual"][0]-info["actual"][1]:+.2f} · Generated IDs {info["tokens"]}')
        if i<300:
            parts.append(f' · <a href="runs/milestone4/cf_{i//5*5}.gz">Full raw outcome</a></p>')
            r=cf[i] if i<200 else zs[i-200]
            rows=[['Run','Rank','Free','Layer','Scale','Entries','Hidden before → after','Lost','Strict','P(strict)','P(harm)']]
            for v,t in r['events'].items():
                arm=d['arms'][v]
                change=t['change'][0]
                b=t['after'];a=r['before']
                if i<200:
                    y=event(a,b);txt=f'{a[1]:+.2f} → {b[1]:+.2f}'
                else:
                    y=zmetric(a,b);txt=f'{mean(a[1]):.2f} → {mean(b[1]):.2f}'
                p=arm.get('forecast')
                rows.append([v,arm['rank'],'yes' if arm['score']>lock['cuts'][v]['cut'] else '–',change['matrix']+' '+str(change['layer']),f"{change['strength']:.3f}",f"{change['entries_changed']:,}",txt,y[2],y[0],as_pct(p[4]) if p else '–',as_pct(p[2]) if p else '–'])
            parts.append(table(rows))
        else:parts.append('</p>')
        if i in lookup:
            q=lookup[i]
            parts.append('<p>Generated answers · first seed · all policies forced</p>')
            parts.append(table([['Prompt','Original',*names],*[[prompt,q['before'][j],*[q['events'][tag1(k)]['text'][j] for k in names]] for j,prompt in enumerate(q['prompts'])]]))
            parts.append('<p>Accepted answers · '+html.escape(', '.join(q['gold']))+'</p>')
            if i>=300:
                parts.append(table([['Run','Layer','Matrix','Scale','Changed entries'],*[[v,t['change'][0]['layer'],t['change'][0]['matrix'],round(t['change'][0]['strength'],3),t['change'][0]['entries_changed']] for v,t in q['events'].items()]]))
        yield bench,subject,''.join(parts)
def trace_html():
    return ''.join('<details><summary>'+html.escape(b+' · '+s)+'</summary><div style="overflow:auto">'+t+'</div></details>' for b,s,t in traces())
def resources():
    worker,scope,device,charge=write_counts()
    rows=[[r['end'],r['code'],f"{r['seconds']/60:.2f}",r['peak'],r['breaks'],f"{int(r['scope']['memory.peak'])/2**30:.2f}",dict(x.split() for x in r['scope']['memory.events'].splitlines())['oom_kill'],f"{r.get('worker_writes',0)/2**20:.3f}"] for r in log]
    return f"""### Hardware and evidence

The RTX 3050 laptop GPU ran one worker at a time under a 5 GiB host memory limit with worker swap disabled. The monitor paused at 79°C and resumed at 69°C. It recorded a maximum sampled temperature of {max(r['peak'] for r in log)}°C, {sum(r['breaks'] for r in log)} cooling pauses and {sum(r['seconds'] for r in log)/60:.1f} minutes of logged stages. The largest reported PyTorch allocation was {max(read(r['end']+'.done').get('peak',0) for r in log if r['code']==0):,} MiB. Memory peaks include file cache and persist across stages within one scope.

{mdtable(['Stage','Exit','Min','Peak °C','Pauses','RAM GiB','OOM kills','Worker MiB'],rows)}

The first trace pass stopped on an exact equality check. The first generation attempt stopped before loading Qwen when free memory fell below 7 GiB. The first MMLU-Pro run was stopped by request overnight. Restarting these stages preserved completed batches. The restart buffer was 7,900 MiB.

The final three completed stages account for {sum(max(t['worker_writes'],t['scope_writes']) for t in log[-3:])/2**20:.2f} MiB of sampled charges after the overnight stop.

The sampled worker and cgroup write totals were {worker:.2f} and {scope:.2f} MiB. They overlap. The guard charges the larger measure per stage, totaling {charge:.2f} MiB against a 48 MiB budget, with a 12 MiB limit per stage. The device-wide change was {device:.1f} MiB from all processes during these stages. These samples exclude publication and can miss writes between readings. The notebook and report have a separate combined publication budget of 48 MiB.

[Protocol](runs/milestone4/protocol.json) · [Decision lock](runs/milestone4/propose4.done) · [Forecasts](runs/milestone4/predictions.gz) · [Interventions](runs/milestone4/blind.gz) · [All proposals](runs/milestone4/actions.gz) · [Validation thresholds](runs/milestone4/freeze4.done) · [All run files](runs/milestone4/) · [Hardware log](runs/milestone4/monitor.jsonl) · [Reload results](runs/milestone4/replay4.done)

[Guard](milestone4_guard.py) · [Inputs](milestone4.py) · [Paired edits](milestone4_trace.py) · [Policy](milestone4_policy.py) · [Evaluation](milestone4_test.py) · [Analysis](milestone4_results.py)

Benchmark sources include [CounterFact and zsRE](https://rome.baulab.info/data/dsets/), [MQuAKE v2](https://github.com/princeton-nlp/MQuAKE), [BoolQ](https://github.com/google-research-datasets/boolean-questions) and [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro). No original model checkpoint was overwritten."""
def manifest():
    files=list(ROOT.glob('milestone4*.py'))+[p for p in P.rglob('*') if p.is_file()]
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
    def md(text):return new_markdown_cell(text,metadata=dict(dwsp_m4_kind='narrative'))
    def block(k,count):
        out=[new_output('display_data',data={m:t},metadata={}) for m,t in outputs(k)]
        return new_code_cell("from milestone4_results import present\npresent("+repr(k)+")",outputs=out,execution_count=count,metadata={'dwsp_m4_kind':str(k)})
    toc=' · '.join(f'[{n}](#phase-{n})' for n in titles)
    models=mdtable(['ID','Controller'],[[k,spec['versions'][k]] for k in names])
    cells=[md('<a id="m4-index"></a>\n## Milestone 4 results · Learning from Qwen’s internal traces\n\n'+headline()+'\n\n'+target_table()+'\n\n'+models+'\n\n'+checks+'\n\n**Phases** '+toc+' · [Traces](#m4-traces) · [Run log](#m4-resources)')]
    for n in titles:
        cells.extend([md(f'<a id="phase-{n}"></a>\n## Phase {n} · {titles[n]}\n\n'+notes(n)+'\n\n[Milestone 4 index](#m4-index)'),block(n,n-35)])
    cells.extend([md("""<a id="m4-traces"></a>
## Decisions and observed changes

A rank of 100 or less on CounterFact or 50 or less on zsRE means the policy selected this case. Free shows the validation cutoff decision. Executed controls are exact. Intermediate scores, forecasts and initial controls in the archive are rounded to five decimals. We measured every proposal independently. Hidden shows the rephrase preference margin on CounterFact and teacher-forced token accuracy on zsRE. Strict is a binary indicator."""),block('traces',11),md('<a id="m4-resources"></a>\n## Run log and programs'),block('resources',12)])
    code=''.join('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>' for p in sorted(ROOT.glob('milestone4*.py')))
    cells.append(new_code_cell("from pathlib import Path\nimport html\nfrom IPython.display import HTML, display\nfor p in sorted(Path('.').glob('milestone4*.py')):\n    display(HTML('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>'))",outputs=[new_output('display_data',data={'text/html':code})],execution_count=13,metadata={'dwsp_m4_kind':'programs','dwsp_inputs':manifest()}))
    cells.append(md('## Milestone 4 conclusion\n\n'+conclusion()+'\n\n[Milestone 4 index](#m4-index) · [Project contents](#contents)'))
    return cells
def verify_section(book):
    status=validation()
    cells=[c for c in book['cells'] if c['metadata'].get('dwsp_milestone')==4]
    blocks={c['metadata'].get('dwsp_m4_kind'):c for c in cells if c['cell_type']=='code'}
    for f,h in blocks['programs']['metadata']['dwsp_inputs'].items():check(sha(ROOT/f)==h,'Evidence changed '+f)
    for n in titles:check(''.join(blocks[str(n)]['outputs'][0]['data']['text/markdown'])==tab(n),'Phase '+str(n))
    check(''.join(blocks['traces']['outputs'][0]['data']['text/html'])==trace_html(),'Trace mismatch')
    return status
if __name__=='__main__':
    import master_notebook as mn
    if sys.argv[1:]==['--append']:
        check(sha(mn.MASTER)==oldsha,'Original master changed')
        cells=make_cells()
        verify_section(mn.extended(mn.read(mn.MASTER),4,'milestone-04','Learning from Qwen’s internal traces',cells))
        mn.append_section(4,'milestone-04','Learning from Qwen’s internal traces',cells)
    if sys.argv[1:] in (['--append'],['--check']):
        print(verify_section(mn.read(mn.MASTER)))
    else:print(validation())



