"""Milestone 5. Offline analysis from locked decisions, scored outcomes and reload checks."""
import base64,gzip,hashlib,html,io,json,sys,math
from functools import lru_cache
from pathlib import Path
from statistics import mean
from collections import Counter
import numpy as np
from milestone2_results import check,sha,auroc,mdtable,starts,as_pct,interval
import milestone2_results as earlier
ROOT=Path(__file__).resolve().parent
P=ROOT/'runs/milestone5'
M=(Path.home() / 'Models/DWSP-d1-omni-600M-scorer/milestone5')
oldsha='970962bbdc6ad40636a7c8fd72a7230c8c108a92e82b8ba6e68738943af5b5d4'
names=dict(A='M4 full trace',B='M4 activations',C='Fixed layer 0',D='Numeric graph',E='Structure',F='Weights',G='Activations',H='Gradients',I='Interventions',J='Interference',K='Graph + feedback',L='Random + feedback')
titles={46:'How we represented Qwen’s weights',47:'Which groups are close in each graph?',48:'What changed after a group was suppressed?',49:'How the twelve controllers learned',50:'Which weights did the policies edit?',51:'Can the graph predict intervention effects?',52:'Can it predict success and damage?',53:'Twelve versions on unseen CounterFact requests',54:'Does the right wiring matter?',55:'When should the controller abstain?',56:'Do the changes transfer to new questions?',57:'General ability, reproducibility and conclusion'}
relations=['Structure','Weight','Activation','Gradient','Causal','Interference']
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
def graph_checks():
    global spec,seeds,graph,adj
    spec=read('protocol.json');seeds=spec['seeds']
    check(sha(P/'protocol.json')==read('register.done')['sha'],'Registration')
    receipt=read('graph5.done')
    check(sha(P/'graphs.npz')==receipt['digest'],'Graph hash')
    panel=spec['graph_panel']
    check(len(set(panel))==192 and min(panel)>=0 and max(panel)<400 and receipt['subjects']==panel,'Training-only graph')
    with np.load(P/'graphs.npz') as z:graph={k:z[k] for k in z.files}
    check(all(np.isfinite(t).all() for t in graph.values()),'Invalid graph')
    adj=np.zeros((6,192,192))
    np.put_along_axis(adj,graph['dst'].astype(int),graph['weight'],axis=2)
    check((np.count_nonzero(adj,axis=(1,2))==receipt['edges']).all() and not np.trace(adj,axis1=1,axis2=2).any(),'Edge list')
    check(np.allclose(adj.sum(2),np.round(adj.sum(2))) and graph['margin'].shape==(192,8),'Graph rows')
    layer=np.arange(192)//8
    check(np.all((layer[None,:]>layer[:,None])|(adj[4]==0)),'Causal direction')
    check(np.all((layer[None,:]-layer[:,None]==1)|(adj[0]==0)),'Structural direction')
def training():
    global meta,blind,forecasts
    graph_checks()
    meta=[]
    for j,h in enumerate(read('capture5.done')['hashes']):
        path=P/f'trace_{480+j*20}.npz'
        check(sha(path)==h,'Trace checksum')
        with np.load(path) as z:
            check(z['t'].shape==(20,24,6,32) and z['t'].dtype==np.int8,'Trace layout')
            meta.extend(json.loads(gzip.decompress(z['meta'].tobytes())))
    check([q['id'] for q in meta]==spec['cf']+[z[0] for z in spec['zs']]+spec['mq'],'Trace order')
    blind=read('blind.gz');forecasts=read('predictions.gz')
    check(sha(P/'predictions.gz')==read('propose5.done')['predictions'] and sha(P/'propose5.done')==read('blind5.done')['commit'],'Blind lock')
    check([t['index']-480 for t in blind]==spec['blind_panel'],'Intervention panel')
    for t in blind:check(t['id']==meta[t['index']-480]['id'] and np.shape(t['delta'])==(4,3),'Impact ID')
    check(sha(P/'requests.safetensors')==read('requests5.done')['hash'],'Request tensors')
def setup():
    global ds,lock,cf,zs,adapters,rewards,ablation,log,gen,multi,mmlu,boolean,alltags,val
    earlier.setup();training()
    lock=read('freeze5.done');p=read('propose5.done');run=read('evaluate5.done')
    check(sha(P/'actions.gz')==p['actions'] and p['protocol']==lock['protocol']==sha(P/'protocol.json'),'Proposals changed')
    check(sha(P/'propose5.done')==lock['decision'] and sha(P/'freeze5.done')==run['lock'],'Broken lock')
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
    check(not ids.intersection(map(norm,read('../milestone4/actions.gz')[:320])),'Overlap with M4')
    check(not set(spec['mmlu']).intersection(read('../milestone4/protocol.json')['mmlu']),'M4 MMLU overlap')
    hist=[]
    for folder in ('phase16','milestone1'):hist.extend(read('../'+folder+'/decisions.json'))
    for f in ['counterfact-ranked-20261213T165909Z/counterfact_candidates.jsonl','counterfact-direct-20261213/fresh_counterfact.jsonl','locality-20261214/counterfact_candidates.jsonl']:
        hist.extend(json.loads(x) for x in (P.parent/f).read_text().splitlines())
    for folder in ['train','val','test','zs']:hist.extend(json.loads(p.read_text()) for p in (P.parent/'phase15'/folder).glob('*.json'))
    check(not ids.intersection(map(norm,hist)),'Historical overlap')
    check(len(set(map(norm,hist+earlier.ds)))==1640,'Historical list')
    check(not set(spec['mmlu']) & set(earlier.spec['mmlu']),'Prior MMLU-Pro overlap')
    check(len({d['id'] for d in ds[320:]})==80,'Validation subject pairing')
    adapters={f+'_'+k:v for f in ['fit51','fit52','fit53','online5'] for k,v in read(f+'.done')['checkpoints'].items()}
    check(len(adapters)==33,'Adapters missing')
    for q in adapters.values():check(sha(q['path'])==q['hash'],'Adaptation '+q['path'])
    for f,h in spec['hashes'].items():check(sha(ROOT/'data'/f)==h,'Source '+f)
    rewards=[]
    for s in seeds:
        rows=read(f'reward_{s}.gz')['events']
        for k in 'KL':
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
        options=[(ds[320+i]['arms'][v]['score'],2*t['events'][v]['strict']-1.35*t['events'][v]['harm']-.255*t['events'][v]['lost']-.06) for i,t in enumerate(val)]
        cut=lock['cuts'][v]['cut']
        check(abs(sum(q for s,q in options if s>cut)-lock['cuts'][v]['reward'])<1e-6,'Threshold reward')
    gen=sum([read(f'gen_{j}.gz') for j in range(0,70,5)],[])
    check([t['index'] for t in gen]==spec['forced']+list(range(300,320)) and all(t['id']==ds[t['index']]['id'] for t in gen),'Generation coverage')
    multi=gen[50:]
    mmlu=read('mmlu5.done');boolean=read('boolq.gz')
    check(sorted(mmlu['ids'])==sorted(spec['mmlu']) and len(set(mmlu['ids']))==70 and set(map(int,mmlu['events']))==set(spec['general']),'MMLU-Pro split')
    check(sorted(boolean['ids'])==list(range(3270)),'BoolQ coverage')
    check({v:sum((x>=.5)==y for x,y in zip(p,boolean['gold'],strict=True)) for v,p in boolean['scores'].items()}==read('bool5.done')['right'],'BoolQ score')
    log=[json.loads(t) for t in (P/'monitor.jsonl').read_text().splitlines() if '"end"' in t]
    for t in log:
        check(int(t['scope']['memory.max'])==5*2**30 and t['scope']['memory.swap.max']=='0','Guard')
    check(set('register graph5 capture5 requests5 fit51 fit52 fit53 online5 propose5 freeze5 blind5 evaluate5 language5 mmlu5 bool5 replay5'.split())<={t['end'] for t in log if t['code']==0},'Missing stage')
    check(all(len(r['events'])==12 for r in gen) and len(mmlu['events'])==3 and all(len(v)==12 for v in mmlu['events'].values()),'Transfer coverage')
    check(all(len(r['shuffled'])==6 for r in (cf[i] for i in spec['forced'])),'Trace ablation coverage')
    for i in spec['forced']:
        for key,obs in cf[i]['shuffled'].items():
            a=forecasts['shuffle'][key][str(i)]
            check(obs['change'][0]['layer']==a['layers'][0] and (obs['change'][0]['matrix']=='up')==a['up'],'Control patch')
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
    rng=np.random.default_rng(460057)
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
    return read('bool5.done')['right'][tag1(k) if k else 'base']
def replay():
    checks=read('replay5.done')['checks']
    check(len(checks)==72 and len({(t['index'],t['tag']) for t in checks})==72,'Replay count')
    return sum(all(t[k] for k in ['before','after','change']) for t in checks)

def rank(a):
    a=np.array(a).flatten()
    return (a[:,None]>a).sum(1)+.5*(a[:,None]==a).sum(1)
def corr(a,b):
    x=rank(a);y=rank(b)
    return np.corrcoef(x,y)[0,1] if x.std()*y.std()>0 else 0.
def rho(k):
    a=np.mean([[corr(p,np.abs(r['delta'])) for p,r in zip(forecasts['impact'][v],blind,strict=True)] for v in tags(k)],0)
    return [a.mean(),*np.quantile(np.random.default_rng(460057).choice(a,(5000,len(a))).mean(1),[.025,.975])]
def post(k):
    out=[]
    for v in tags(k):
        diff=np.array([np.subtract(cf[i]['events'][v]['trajectory'],cf[i]['initial']) for i in spec['blind_panel']])
        actual=np.sign(diff)*np.log1p(abs(diff))
        p=np.array(forecasts['post'][v])
        out.append([np.abs(p-actual).mean(),np.abs(actual).mean(),corr(p[:,-1],actual[:,-1])])
    return np.mean(out,0)
def control(mode='intact'):
    out=[]
    for v in tags('K'):
        row=[]
        for i in spec['forced']:
            r=cf[i]
            y=r['events'][v] if mode=='intact' else r['shuffled'][v+'_'+mode]
            row.append(event(r['before'],y['after'])[:3])
        out.append(row)
    return np.mean(out,0)
def control_ci(mode):
    delta=control()-control(mode)
    draws=np.random.default_rng(460057).integers(0,len(delta),(5000,len(delta)))
    return np.stack([delta.sum(0),*np.quantile(delta[draws].sum(1),[.025,.975],axis=0)],1)
def overlap():
    a=(adj>0).reshape(6,-1).astype(float)
    both=a@a.T
    return both/(a.sum(1)[:,None]+a.sum(1)-both)
def depth(k):
    return np.array([layers(k).count(i)/len(layers(k)) for i in range(24)])
def loss(k,n):
    return np.mean([[r[str(n)] for r in adapters['fit5'+str(i+1)+'_'+k+str(s)]['epochs']] for i,s in enumerate(seeds)],0)
def frontier(k):
    out=[]
    for v in tags(k):
        order=np.argsort([a['arms'][v]['rank'] for a in ds[:200]])
        sums=values(v,'forced')[order,:4].cumsum(0)
        out.append(sums[sums[:,2]<=10][-1])
    return np.mean(out,0)
def targets():
    s,h=total('K')[1:3];z=total('K',z=True)[1]
    pp=general('K')[1]
    sa,ha=pred('K')[:2]
    gap=gaps('K','L')[0]
    lost=total('K')[3];r=rho('K')[0]
    return [['Strict / 100','≥ 30',f'{s:.1f}',s>=30],['Harmful / 100','≤ 15',f'{h:.1f}',h<=15],
      ['Neighbors lost','≤ 20',f'{lost:.1f}',lost<=20],
      ['Intervention rank correlation','≥ 0.70',f'{r:.3f}',r>=.7],
      ['Strict AUROC','≥ 0.80',f'{sa:.3f}',sa>=.80],['Harm AUROC','≥ 0.80',f'{ha:.3f}',ha>=.8],
      ['zsRE strict / 50','≥ 10',f'{z:.1f}',z>=10],
      ['K minus L strict','95% lower bound > 0',ci(gap),gap[1]>0]]
def target_table():
    return mdtable(['K · primary version','Target','Measured','Result'],[[*t[:3],'Met' if t[-1] else 'Missed'] for t in targets()])
def write_counts():
    return [sum(r.get(k,0) for r in log)/2**20 for k in ['worker_writes','scope_writes','device_writes']]+[sum(max(r.get('worker_writes',0),r.get('scope_writes',0)) for r in log)/2**20]
def validation():
    setup()
    for k in names:
        for mode in ('selected','forced','free'):
            for z in (True,False):avg(k,mode,z)
        cfgen(k);general(k)
    return f'Milestone 5 verified {len(alltags)*300:,} isolated CounterFact and zsRE measurements from 300 subjects, {len(val)*len(alltags)} validation measurements, 70 generation cases per version and {replay()}/72 exact reload checks.'

def cross(i,j):
    out=[]
    for seed in seeds:
        a=values(i+str(seed if i!='C' else 2101))[:,0]
        b=values(j+str(seed if j!='C' else 2101),'forced')[:,1:4]
        out.append(a[:,None]*b)
    return np.mean(out,axis=0)
def swap_summary():
    lines=[]
    for i in 'KLCA':
        for j in 'KL':
            q=cross(i,j)
            lines.append([i,j,*[f'{x:.1f}' for x in q.sum(0)]])
    return mdtable(['Select','Apply','Strict','Harmful','Lost'],lines)


captions={46:'Six ways to connect the same 192 weight groups',47:'How the definition of closeness changes the neighbors',48:'Effects of 1,536 group suppressions across 192 prompts',49:'Learning from prior edits and interventions',50:'Layer choices and the size of the weight changes',51:'Forecasting the effects of 480 held-out interventions',52:'Do forecasts separate successes and damage?',53:'CounterFact at a fixed budget of 100 edits',54:'Changing only the edges of the trained K controller',55:'Edit coverage and risk at validation cutoffs',56:'Transfer to new wording and generated answers',57:'Effects on general questions and the decision head'}
def layer_graph(g):
    return g.reshape(24,8,24,8).sum((1,3))/8
teal='#00796e';rust='#b64b24';blue='#466ca7';ink='#18344a';gold='#ad851f'
def plot(n):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
      'axes.edgecolor':'#abc0c7','axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.titleweight':'bold','axes.titlepad':12})
    one=False
    if n==46:
        fig,grid=plt.subplots(2,3,figsize=(12.5,8.6),layout='constrained')
        fig.get_layout_engine().set(hspace=.14)
        for j,a in enumerate(grid.flat):
            im=a.imshow(layer_graph(adj[j]),cmap='Blues',vmin=0,vmax=1,interpolation='nearest')
            a.set(title=relations[j],xlabel='Destination layer',ylabel='Source layer',xticks=[0,6,12,18,23],yticks=[0,6,12,18,23])
        fig.colorbar(im,ax=grid,shrink=.7,label='Mean share of outgoing weight')
        ax=grid[0]
    elif n==53:
        fig,panels=plt.subplots(2,2,figsize=(12.3,10.2),layout='constrained')
        ax=panels[0]
    else:fig,ax=plt.subplots(1,1 if one else 2,figsize=(12.5,5.2 if n<53 else 5.6),layout='constrained')
    def bar(a,x,labels,heading,col,fmt='%.1f',fixed=None):
        y=np.arange(len(labels))
        bars=a.barh(y,x,height=.58,color=col)
        a.set_yticks(y,labels)
        a.invert_yaxis()
        a.tick_params(axis='y',length=0)
        a.set_axisbelow(True);a.grid(axis='x',alpha=.19)
        if n!=53:a.bar_label(bars,fmt=fmt,padding=4)
        else:
            for i,v in enumerate(x):
                a.text(.98,i,f'{v:.1f}',ha='right',va='center',transform=a.get_yaxis_transform(),fontweight='bold')
        mx=max(1,max(x))
        a.set_xlim(min(0,min(x)*1.45-.01),fixed or mx*1.25+.05)
        a.set_title(heading,loc='left',fontsize=11)
    labels=[name(k) for k in names]
    if n==47:
        jac=overlap()
        ax[0].imshow(jac,cmap='Blues',vmin=0,vmax=1)
        for i in range(6):
            for j in range(6):
                ax[0].text(j,i,f'{jac[i,j]:.2f}',ha='center',va='center',color='white' if jac[i,j]>.5 else ink)
        ax[0].set_yticks(range(6),relations)
        ax[0].set_xticks(range(6),relations,rotation=32,ha='right')
        ax[0].set_title('Shared directed edges · Jaccard index')
        a=ax[1];a.axis('off');a.set_xlim(0,1);a.set_ylim(-.5,5.5)
        a.set_title('Two strongest links from layer 10, group 0',fontsize=11)
        for j,(r,t) in enumerate(zip(relations,adj)):
            col=[ink,blue,teal,gold,rust,'#76558d'][j]
            y=5-j
            a.plot([.11,.39],[2.5,y],color=col,lw=1.4,zorder=1)
            a.text(.40,y,r,ha='center',va='center',bbox=dict(boxstyle='round,pad=.35',fc=col,ec='none'),color='white',size=9)
            for sign,v in zip([1,-1],np.argsort(-t[80])[:2]):
                yy=y+sign*.20
                a.annotate('',(.70,yy),(.48,y),arrowprops=dict(arrowstyle='->',lw=1.3,color=col),zorder=1)
                a.text(.72,yy,f'L{v//8} · G{v%8}    {t[80,v]:.3f}',va='center',fontsize=9)
        a.text(.11,2.5,'L10\nG0',ha='center',va='center',color='white',bbox=dict(boxstyle='circle,pad=.52',fc=ink,ec='white'))
    if n==48:
        d=np.abs(graph['margin']).reshape(8,24,8).mean(0)
        for axis in ax:axis.set_xlabel('Suppressed layer')
        for a,mat,title,ylabel in [(ax[0],d.T,'Mean absolute change in first-token gap','Group'),(ax[1],layer_graph(graph['influence']).T,'Mean downstream response · summed groups','Destination layer')]:
            im=a.imshow(mat,aspect='auto',cmap='magma',interpolation='nearest')
            a.set(xlabel='Suppressed layer',ylabel=ylabel)
            a.set_title(title,fontsize=11)
            fig.colorbar(im,ax=a,orientation='horizontal',shrink=.7,pad=.15)
    if n==49:
        for a,m,title in zip(ax,[2,6],['Paired edits · joint loss','Activation interventions · scaled loss']):
            for k in 'DEFGHIJKL':a.plot(range(1,9),loss(k,m),label=k,lw=2 if k in 'KL' else 1)
            a.set_xlabel('Epoch · mean of three seeds')
            a.set_title(title,fontsize=11)
            a.legend(frameon=False,ncol=5,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.13))
    if n==51:
        keys='DEFGHIJKL'
        for j,k in enumerate(keys):
            mid,lo,hi=rho(k)
            ax[0].errorbar(mid,j,xerr=[[mid-lo],[hi-mid]],fmt='o',capsize=4,color=teal if k=='K' else blue)
        ax[0].set_yticks(range(len(keys)),[name(k) for k in keys]);ax[0].invert_yaxis()
        ax[0].set_xlim(-.12,1);ax[0].axvline(.7,color=ink,ls='--')
        ax[0].set_xlabel('Within-subject rank correlation · 95% interval')
        y=np.arange(3)
        for i in range(2):
            b=ax[1].barh(y+(i-.5)*.34,[post(k)[i] for k in 'IKL'],height=.32,color=[teal,blue][i],label=['Predicted change','Zero change'][i])
            ax[1].bar_label(b,fmt='%.2f',padding=3)
        ax[1].set_yticks(y,[name(k) for k in 'IKL']);ax[1].margins(x=.2)
        ax[1].legend(frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(0,1))
        ax[1].set_xlabel('Post-edit absolute error on signed log scale')
    if n==50:
        a=np.array([[layers(k).count(i)/len(layers(k)) for i in range(24)] for k in names])
        im=ax[0].imshow(a,aspect='auto',cmap='Blues',vmin=0,vmax=1)
        ax[0].set_yticks(range(12),labels);ax[0].set_xticks(range(0,24,2))
        ax[0].set_xlabel('Layer index · share of proposals')
        fig.colorbar(im,ax=ax[0],orientation='horizontal',shrink=.7,pad=.15)
        bar(ax[1],[float(changes(k)[-1]) for k in names],list(names),'Million entries changed per selected edit',blue,'%.2f')
    if n==52:
        for j in range(2):
            keys=[k for k in names if k!='C']
            bar(ax[j],[pred(k)[j] for k in keys],[name(k) for k in keys],['Strict success · AUROC','Any neighbor lost · AUROC'][j],[teal,rust][j],'%.3f',1.14)
            ax[j].axvline(.5,color=ink,ls='--',lw=1)
    if n==53:
        for j,head in enumerate(['Strict successes','Harmful edits']):
            bar(ax[j],[total(k)[j+1] for k in names],[name(k) for k in names],head,[teal,rust][j],fixed=1.28*max(1,max(values(v)[:,j+1].sum() for v in alltags)))
            for y,k in enumerate(names):
                x=[values(v)[:,j+1].sum() for v in tags(k)]
                ax[j].scatter(x,y+(np.arange(len(x))-(len(x)-1)/2)*.13,s=21,zorder=5,color=ink,edgecolor='white',linewidth=.5)
            ax[j].set_xlabel('Mean per 100 edits · dots show individual runs')
        for a,k in zip(panels[1],'KL'):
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
    if n==54:
        labels=['Real edges','Scrambled','Isolated']
        for a,j,heading,color in zip(ax,[0,1],['Strict successes','Harmful edits'],[teal,rust]):
            bar(a,[control(m).sum(0)[j] for m in ['intact','scramble','isolated']],labels,heading,color)
            a.set_xlabel('Mean per 50 forced requests')
    if n==55:
        bar(ax[0],[total(k,'free')[0] for k in names],labels,'Accepted edits out of 200',blue)
        y=np.arange(len(names))
        for j,lab in enumerate(['Strict','Harmful']):
            b=ax[1].barh(y+(j-.5)*.38,[total(k,'free')[j+1] for k in names],.34,label=lab,color=[teal,rust][j])
            ax[1].bar_label(b,fmt='%.1f',padding=3,fontsize=8)
        ax[1].set_yticks(y,list(names));ax[1].invert_yaxis();ax[1].margins(x=.18,y=.025)
        ax[1].legend(ncol=2,loc='lower left',bbox_to_anchor=(0,1),frameon=False)
        ax[1].set_xlabel('Mean counts at validation cutoff')
    if n==56:
        bar(ax[0],[100*(avg(k,z=True)[:,5].mean()-avg(k,'base',True)[:,5].mean()) for k in names],labels,'zsRE · change in rephrase token accuracy (pp)',teal,'%+.1f')
        bar(ax[1],[cfgen(k)[1] for k in names],labels,'CounterFact · generated rephrase hits per 50',blue,'%d')
    if n==57:
        bar(ax[0],[general(k)[1] for k in names],labels,'MMLU-Pro · percentage point change',blue,'%+.2f')
        keys=['']+[k for k in names if k not in 'CD']
        bar(ax[1],[100*boolacc(k)/3270 for k in keys],['Base']+[name(k) for k in keys[1:]],'BoolQ · accuracy (%)',teal,'%.1f',111)
    fig.suptitle(captions[n],fontsize=15,fontweight='bold')
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=116,bbox_inches='tight',pad_inches=.17)
    plt.close(fig)
    return buf.getvalue()


def feedback_table():
    rows=[]
    for k in 'KL':
        for s in seeds:
            t=[q for q in read(f'reward_{s}.gz')['events'] if q['model']==k]
            rows.append([k,s,len(t),sum(q['strict'] for q in t),sum(q['harm'] for q in t),sum(q['action']['up'] for q in t),f"{mean(q['feedback'] for q in t):+.3f}"])
    return rows
def action_examples():
    rows=[]
    for idx in (1,2):
        for i,a in enumerate(values('K2101')):
            if a[0] and a[idx]:
                t=cf[i]['events']['K2101'];q=t['change'][0];act=ds[i]['arms']['K2101']
                rows.append([ds[i]['subject'],ds[i]['id'],'Strict' if idx==1 else 'Harm',str(q['layer'])+' '+q['matrix'],
                    f"{q['strength']:.3f}",f"{q['entries_changed']:,}",f"{cf[i]['before'][1]:+.2f} → {t['after'][1]:+.2f}",int(a[3]),as_pct(act['forecast'][4]),as_pct(act['forecast'][2])])
                break
    return rows


def tab(n):
    if n==46:
        rows=[]
        for r,g in zip(relations,adj):
            i,j=g.nonzero()
            rows.append([r,len(i),len(set(i)),as_pct(np.mean(i//8==j//8)),as_pct(np.mean(j//8>i//8)),f"{np.mean(abs(i//8-j//8)):.2f}"])
        return mdtable(['Graph','Edges','Active sources','Same layer','Forward','Mean depth gap'],rows)
    if n==47:
        return mdtable(['Shared edges',*relations],[[r,*[f'{x:.3f}' for x in v]] for r,v in zip(relations,overlap())])+'\n\n'+mdtable(['Layer 10 · group 0','Top destinations (layer/group)'],[[r,', '.join(f'{i//8}/{i%8} ({g[80,i]:.2f})' for i in np.argsort(-g[80])[:4])] for r,g in zip(relations,adj)])
    if n==48:
        d=abs(graph['margin']).reshape(8,24,8)
        return mdtable(['Suppressed layer','Tests','Mean absolute gap change','90th percentile','Zero effect'],[[i,64,f'{d[:,i].mean():.3f}',f'{np.quantile(d[:,i],.9):.3f}',int((d[:,i]==0).sum())] for i in range(24)])
    if n==49:
        return mdtable(['Arm','Paired loss first','Last','Intervention loss first','Last'],[[name(k),*[f'{loss(k,m)[j]:.4f}' for m in (2,6) for j in (0,-1)]] for k in 'DEFGHIJKL'])+'\n\n'+mdtable(['Arm','Seed','Feedback trials','Strict','Harmful','Up projection','Mean reward'],feedback_table())
    if n==51:
        return mdtable(['Controller','Impact rank [95%]','Post-edit error','Zero-change error','Final change rank'],[[name(k),f'{rho(k)[0]:.3f} [{rho(k)[1]:.3f}, {rho(k)[2]:.3f}]',*([f'{q:.3f}' for q in post(k)] if k in 'IKL' else ['–']*3)] for k in 'DEFGHIJKL'])
    if n==50:
        return mdtable(['Model','Proposals','Up','Layer 0','Distinct layers','Mean Δ L2','Mean entries (M)'],[changes(k) for k in names])+'\n\n'+mdtable(['Subject','ID','Outcome','Matrix','Scale','Entries','Rephrase gap','Lost','P(strict)','P(harm)'],action_examples())
    if n==52:
        return mdtable(['Model','Strict AUC','Harm AUC','Strict Brier','Harm Brier','Est. strict','Est. harm','Actual strict','Actual harm'],[[name(k),*[f'{x:.3f}' for x in pred(k)]] for k in names if k!='C'])
    if n==53:
        return '\n\n'.join(['### Top 100 per version',summary(),
            mdtable(['Unedited','Edits','Strict','Harmful','Lost','Source','Rephrase','Nearby','CF+'],[['Qwen',*line('K','base')[1:]]]),
            mdtable(['Paired difference','Strict [95%]','Harmful [95%]','Lost [95%]'],[['K minus '+k,*[ci(t) for t in gaps('K',k)]] for k in 'LABCD']),
            '### All proposals applied independently',summary('forced'),'### Selection and construction exchanged',swap_summary(),'### Results by seed',
            mdtable(['Seed','Edits','Strict','Harmful','Lost'],[[v,*map(int,values(v)[:,:4].sum(0))] for v in alltags])])
    if n==54:
        return '\n\n'.join([mdtable(['Input to K','Layer changes /200','Selection changes /200','Absolute dose control shift'],[[label,*[f"{mean(ablation[v][label][m] for v in tags('K')):.3f}" for m in ('layer','selection','strength')]] for label in ablation[tag1('K')]]),
           mdtable(['Same 50 subjects','Strict','Harmful','Lost'],[[m,*[f'{x:.1f}' for x in control(m).sum(0)]] for m in ['intact','scramble','isolated']]),
           mdtable(['Paired difference','Strict [95%]','Harmful [95%]','Lost [95%]'],[['Intact minus '+m,*map(ci,control_ci(m))] for m in ['scramble','isolated']])])
    if n==55:
        return '\n\n'.join([summary('free'),
            mdtable(['Validation','Already correct edited /20','All requests edited /100'],[[name(k),f"{mean(lock['cuts'][v]['clean_edits'] for v in tags(k)):.1f}",f"{mean(lock['cuts'][v]['kept'] for v in tags(k)):.1f}"] for k in names]),
            mdtable(['Observed ≤10 harmful','Edits','Strict','Harmful','Lost'],[[name(k),*[f'{x:.1f}' for x in frontier(k)]] for k in names])])
    if n==56:
        return summary(z=True)+'\n\n'+mdtable(['Unedited','Edits','Strict','Harmful','Lost','Source','Rephrase','Locality','Hidden first token'],[['Qwen',*line('K','base',True)[1:]]])+'\n\n'+mdtable(['Greedy','CF source /50','CF rephrase /50','MQuAKE source /20','Any chain /20','Questions /60'],[[name(k) if k else 'Original',*cfgen(k)] for k in ['',*names]])
    return mdtable(['Model','MMLU-Pro /210','Δ pp','Lost','Gained','Unique losses','BoolQ /3270'],[[name(k) if k else 'Original',general(k)[0],f'{general(k)[1]:+.2f}',*general(k)[2:],boolacc(k)] for k in ['',*names]])+'\n\n'+target_table()

def lead():
    s,h=total('K')[1:3]
    return f"With all six graphs, d1 averaged {s:.1f} strict successes and {h:.1f} harmful edits per 100 selected requests. The random-head control averaged {total('L')[1]:.1f} successes. The paired difference was {ci(gaps('K','L')[0])}."
def headline():
    return lead()+" The primary test compares pretrained and randomly initialized decision heads. Phase 54 separately tests whether accurate graph connections help. Counts average three training seeds, except for deterministic C. Brackets give paired 95% bootstrap intervals."
def conclusion():
    gap=gaps('K','L')[0]
    verdict='The pretrained head won on this split.' if gap[1]>0 else 'The random head won on this split.' if gap[2]<0 else 'The interval includes zero, leaving the benefit of pretraining uncertain.'
    return headline()+' '+verdict+f" C and D tied at 25 strict successes per 100 edits. They caused 30.0 and 35.7 harmful edits, respectively. The prior activation controller B beat K by nine successes on the same subjects. Comparing twelve versions makes that ranking exploratory. K met {sum(bool(t[3]) for t in targets())} of eight criteria. At the validation cutoff K attempted only 3.3 edits per 200 requests on average. The low number of harmful edits at that cutoff came with almost no successful changes.\n\nOn the same 50 forced requests, intact edges gave {control().sum(0)[0]:.1f} strict successes. Scrambled edges gave {control('scramble').sum(0)[0]:.1f} and self-only edges gave {control('isolated').sum(0)[0]:.1f}. The intact minus scrambled difference was {ci(control_ci('scramble')[0])}. The results show that the connections influenced which edits d1 chose. They do not establish that the measured edges improved outcomes. The graph summarizes groups of weights, and d1 still uses a fixed executor with Qwen gradients. These isolated edits cannot establish general improvement or robustness to many accumulated changes."

def notes(n):
    if n==46:
        return f"""Each of Qwen’s 24 MLP down projections contributes eight groups of 768 input channels. We use these 192 nodes to summarize relationships between weights. A group can connect to up to eight other groups per relation. Each row distributes one unit of weight unless it has no destination. The maps pool groups into layers. All inputs used to choose edges came from the original Qwen weights or 192 training prompts. The graph stays fixed on new subjects.

For each request the graph carries four measurements per group, including activations at the subject and prompt end, a weight-scaled contribution and reference energy. The controller also receives the earlier trace and gradient features. Across 320 fresh traces, {sum(q['greedy_match'] for q in meta)} first tokens matched cached generation on replay. Mean quantization error was {as_pct(mean(q['relative'] for q in meta))}."""
    if n==47:
        return f"""Structure links all eight groups at the next layer. The weight graph uses absolute cosine similarity of mean down-projection columns. Activation and gradient edges use positive correlations of log activation norms and signed, compressed derivatives of the requested log probability with respect to group gates. The interference proxy correlates alignment with two reference prompts. It estimates shared usage and does not establish that a fact will be damaged.

Shared edges are the intersection divided by the union, ignoring strength. The causal and structural graphs overlap by {as_pct(overlap()[0,4])}, compared with {as_pct(overlap()[1,4])} for causal and weight similarity. Layer 10 group 0 illustrates the different meanings of closeness. Ties among equal structural neighbors are arbitrary."""
    if n==48:
        return """We separately zeroed the eight groups at the last prompt token on eight training subjects per layer. Each batch had two unmodified rows for an equality check. The causal graph uses the mean relative change in downstream MLP inputs. It can include indirect effects through other layers. The last layer has no downstream MLP. Its groups can still change the answer.

The left plot shows the change in the logit gap between requested and original first tokens. We report absolute magnitudes, so a large effect can help or hurt. A zero means no change at the measurement precision."""
    if n==49:
        return """A and B reuse Milestone 4 adapters. C ranks a fixed layer-zero edit by the starting margin. D uses a numerical network. E through J each get a single relation, while K and L get all six. The graph aggregates neighbors using fixed weights. A learned projection feeds these messages into d1’s decision transformer. L starts with a randomly initialized decision head and shares the pretrained request encoder.

For D through L we trained three seeds for eight epochs on 5,196 prior edit trials including 20 clean controls. We reused 1,200 intervention labels and four-depth observations from 1,000 of those edits. K and L then received 64 actual feedback trials each per seed. We increased the loss for neighbor damage relative to Milestone 4. The comparison with A changes both training and inputs. Phase 54 isolates the wiring at inference."""
    if n==50:
        return """The controller ranks layers and sets matrix choice, channel gates, direction controls, strength and density. A fixed executor uses Qwen gradients and reference examples to construct the update. The graph describes down-projection channels even when the final policy selects an up projection. We measured and reversed each edit independently. Layer counts cover all proposals. Change norms and changed entries cover selected edits. Examples show the first selected success and first harmful edit available for K at seed 2101."""
    if n==51:
        return """Before scoring, we locked forecasts on 40 unseen CounterFact subjects. At four layers per subject we measured the effect of suppressing the highest-energy MLP group, suppressing the mixer, or restoring a clean subject state after corrupting its embedding. Each subject contributes a rank correlation across 12 absolute effects. We average seeds and bootstrap the 40 subjects. A constant vector receives zero correlation.

Separately, I, K and L predicted the change in answer preference at depths 6, 12, 18 and 24 after a real edit. The table compares signed-log absolute error with predicting zero change. Final change rank measures the correlation at depth 24."""
    if n==52:
        return """Each policy forecast the outcomes of its own proposals before testing. We measured every proposal including skipped ones. An AUROC of 0.5 corresponds to chance ranking. Smaller Brier scores mean lower squared probability error. C has no learned forecast. An easy-to-predict action can still be ineffective."""
    if n==53:
        return f"""Each controller selects 100 of the same 200 fresh CounterFact requests. Strict success requires preference for the requested answer on the source, a newly successful hidden wording and no previously correct neighbor lost out of eight. Harm counts edits losing at least one. Lost counts individual neighboring answers. Source, rephrase, neighbor and CounterFact+ percentages include all 200 requests, retaining baseline scores for skipped cases. CounterFact+ uses eight prefixed neighbors. After screening, {int(values('K2101','base')[:,4].sum())} requests had positive source margins in the batched retest. We kept the fixed panel.

The primary comparison is K minus L. We resample subjects 5,000 times after averaging seeds. The remaining comparisons are exploratory. The K minus B difference was {ci(gaps('K','B')[0])} strict successes. Using A’s ranking with K’s proposed changes raised the mean to {cross('A','K')[:,0].sum():.1f}. This points to selection as one contributor to the shortfall. Exchanging selection and construction reuses measured proposals from the same seed. These requested changes may be counterfactual. A successful edit does not necessarily improve real-world accuracy."""
    if n==54:
        return """Keeping K’s adapters and the original request fixed, we permuted destination identities with a common random permutation or replaced edges with self-links. We also removed messages or request context for sensitivity checks. Selection changes count both entries and exits in the top 100. Layer changes cover all 200 requests.

On 50 preselected subjects we applied all three sets of proposals across all seeds. Scrambling changed the preferred layer for an average of 78.7 of 200 subjects. Intact edges cost 5.7 more neighboring answers than scrambled edges on the forced panel. This directly checks construction at fixed coverage. It does not retrain the controls or establish whether different edge patterns would help after refitting. Intervals use 5,000 paired resamples of the same subjects."""
    if n==55:
        return """The threshold maximizes validation reward on 80 edit requests and 20 already-correct reversals of validation facts. Reward adds two for strict success, subtracts 1.35 for harm, 0.255 per lost neighbor and 0.06 per edit. The clean counts are in-sample. K accepted just 3.3 of 200 requests on average. The lower damage count at that threshold came with almost no coverage. The last table shows the largest ranked prefix with at most ten harmful edits on the test data. That retrospective cutoff is unavailable at deployment."""
    if n==56:
        return f"""Each controller selected 50 of 100 fresh zsRE requests. Strict requires complete teacher-forced source and newly complete rephrase tokens without losing any previously correct locality token. All twelve versions achieved zero strict successes. The graph shows the smaller changes in token accuracy.

The lower table uses up to 12 generated tokens on 50 fixed CounterFact subjects and 20 single-edit MQuAKE cases at seed 2101. A hit starts with the requested answer or an accepted alias. K got {cfgen('K')[1]} of 50 hidden CounterFact wordings and {cfgen('K')[4]} of 60 follow-up questions. We used real benchmark data with filtered subsets and study-specific scoring. These are separate from leaderboard scores."""
    return f"""Each version received the same 70 fresh MMLU-Pro questions covering 14 subjects after each of three independent edits at seed 2101. The 210 responses reuse questions. BoolQ measures the decision heads on all 3,270 validation items. C and D bypass d1. The unmodified head scored {boolacc('')} and K scored {boolacc('K')}. The original BoolQ validation split is reused across milestones.

In a separate process {replay()}/72 sampled edits reproduced the before and after scores and change statistics exactly. The check covers six requests per version at the first seed. We did not test cumulative editing or long-term retention."""

def table(rows):
    q=[]
    for i,r in enumerate(rows):
        t='td' if i else 'th'
        q.append('<tr>'+''.join('<'+t+'>'+html.escape(str(x)) for x in r)+'</tr>')
    return '<table>'+''.join(q)+'</table>'
def traces():
    lookup={r['index']:r for r in gen}
    for i,d in enumerate(ds[:320]):
        bench='CounterFact' if i<200 else 'zsRE' if i<300 else 'MQuAKE'
        subject=f"{i} · {d['id']} · {d['subject']} · {d['old']} → {d['new']}"
        parts=['<p><a href="runs/milestone5/actions.gz">All locked proposals</a>']
        info=meta[i]
        parts.append(f' · <a href="runs/milestone5/trace_{480+i//20*20}.npz">Trace batch</a> · Offset {i%20} · First-token logit gap {info["actual"][0]-info["actual"][1]:+.2f} · Generated IDs {info["tokens"]}')
        if i<300:
            parts.append(f' · <a href="runs/milestone5/cf_{i//5*5}.gz">Full raw outcome</a></p>')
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

The original temperature monitor was interrupted during BoolQ. At inspection the worker was stopped in its original 5 GiB no-swap scope. Monitoring resumed at 65°C, 123 seconds after the previous sample. The worker continued from memory. We confirmed completion from the receipt, progress log and all 3,270 predictions. Its elapsed time includes the interruption. The cooling pause count and device-wide writes are lower bounds.

The queue waited for 7,900 MiB of available RAM before starting each stage. Nonzero exits, if any, are retained in the run log. See the progress log for stage diagnostics.

The sampled worker and cgroup write totals were {worker:.2f} and {scope:.2f} MiB. They overlap. The guard charges the larger measure per stage, totaling {charge:.2f} MiB against a 48 MiB budget, with a 12 MiB limit per stage. The device-wide change was {device:.1f} MiB from all processes during these stages. These samples exclude publication and can miss writes between readings. The notebook and report have a separate combined publication budget of 48 MiB.

[Graph arrays](runs/milestone5/graphs.npz) · [Protocol](runs/milestone5/protocol.json) · [Decision lock](runs/milestone5/propose5.done) · [Forecasts](runs/milestone5/predictions.gz) · [Interventions](runs/milestone5/blind.gz) · [All proposals](runs/milestone5/actions.gz) · [Validation thresholds](runs/milestone5/freeze5.done) · [All run files](runs/milestone5/) · [Hardware log](runs/milestone5/monitor.jsonl) · [Reload results](runs/milestone5/replay5.done)

[Guard](milestone5_guard.py) · [Inputs](milestone5.py) · [Graph](milestone5_graph.py) · [Policy](milestone5_policy.py) · [Evaluation](milestone5_test.py) · [Analysis](milestone5_results.py)

Benchmark sources include [CounterFact and zsRE](https://rome.baulab.info/data/dsets/), [MQuAKE v2](https://github.com/princeton-nlp/MQuAKE), [BoolQ](https://github.com/google-research-datasets/boolean-questions) and [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro). No original model checkpoint was overwritten."""
def manifest():
    files=list(ROOT.glob('milestone5*.py'))+[p for p in P.rglob('*') if p.is_file()]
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
    def md(text):return new_markdown_cell(text,metadata=dict(dwsp_m5_kind='narrative'))
    def block(k,count):
        out=[new_output('display_data',data={m:t},metadata={}) for m,t in outputs(k)]
        return new_code_cell("from milestone5_results import present\npresent("+repr(k)+")",outputs=out,execution_count=count,metadata={'dwsp_m5_kind':str(k)})
    toc=' · '.join(f'[{n}](#phase-{n})' for n in titles)
    models=mdtable(['ID','Controller'],[[k,spec['versions'][k]] for k in names])
    cells=[md('<a id="m5-index"></a>\n## Milestone 5 results · Can a graph of Qwen’s weights improve editing?\n\n'+headline()+'\n\n'+target_table()+'\n\n'+models+'\n\n'+checks+'\n\n**Phases** '+toc+' · [Traces](#m5-traces) · [Run log](#m5-resources)')]
    for n in titles:
        cells.extend([md(f'<a id="phase-{n}"></a>\n## Phase {n} · {titles[n]}\n\n'+notes(n)+'\n\n[Milestone 5 index](#m5-index)'),block(n,n-45)])
    cells.extend([md("""<a id="m5-traces"></a>
## Decisions and observed changes

A rank of 100 or less on CounterFact or 50 or less on zsRE means the policy selected this case. Free shows the validation cutoff decision. Executed controls are exact. Intermediate scores, forecasts and initial controls in the archive are rounded to five decimals. We measured every proposal independently. Hidden shows the rephrase preference margin on CounterFact and teacher-forced token accuracy on zsRE. Strict is a binary indicator."""),block('traces',13),md('<a id="m5-resources"></a>\n## Run log and programs'),block('resources',14)])
    code=''.join('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>' for p in sorted(ROOT.glob('milestone5*.py')))
    cells.append(new_code_cell("from pathlib import Path\nimport html\nfrom IPython.display import HTML, display\nfor p in sorted(Path('.').glob('milestone5*.py')):\n    display(HTML('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>'))",outputs=[new_output('display_data',data={'text/html':code})],execution_count=15,metadata={'dwsp_m5_kind':'programs','dwsp_inputs':manifest()}))
    cells.append(md('## Milestone 5 conclusion\n\n'+conclusion()+'\n\n[Milestone 5 index](#m5-index) · [Project contents](#contents)'))
    return cells
def verify_section(book):
    status=validation()
    cells=[c for c in book['cells'] if c['metadata'].get('dwsp_milestone')==5]
    blocks={c['metadata'].get('dwsp_m5_kind'):c for c in cells if c['cell_type']=='code'}
    for f,h in blocks['programs']['metadata']['dwsp_inputs'].items():check(sha(ROOT/f)==h,'Evidence changed '+f)
    for n in titles:check(''.join(blocks[str(n)]['outputs'][0]['data']['text/markdown'])==tab(n),'Phase '+str(n))
    check(''.join(blocks['traces']['outputs'][0]['data']['text/html'])==trace_html(),'Trace mismatch')
    return status
if __name__=='__main__':
    import master_notebook as mn
    if sys.argv[1:]==['--append']:
        check(sha(mn.MASTER)==oldsha,'Original master changed')
        cells=make_cells()
        verify_section(mn.extended(mn.read(mn.MASTER),5,'milestone-05','Can a graph of Qwen’s weights improve editing?',cells))
        mn.append_section(5,'milestone-05','Can a graph of Qwen’s weights improve editing?',cells)
    if sys.argv[1:] in (['--append'],['--check']):
        print(verify_section(mn.read(mn.MASTER)))
    else:print(validation())




