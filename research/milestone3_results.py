"""Milestone 3. Offline analysis from locked decisions, scored outcomes and reload checks."""
import base64,gzip,hashlib,html,io,json,sys,math
from functools import lru_cache
from pathlib import Path
from statistics import mean
from collections import Counter
import numpy as np
from milestone2_results import check,sha,auroc,mdtable,starts,as_pct,interval
import milestone2_results as earlier
ROOT=Path(__file__).resolve().parent
P=ROOT/'runs/milestone3'
M=(Path.home() / 'Models/DWSP-d1-omni-600M-scorer/milestone3')
oldsha='8749a99a025602c6442753e931d3ea817760c43a4b61e3150887ad46135c30b9'
names=dict(A='Original d1',B='Old random head',C='Fixed layer 0',D='Numerical',E='Richer request',F='Action forecast',G='d1 + feedback',H='Random + feedback')
titles={28:'Where did the earlier controller lose ground?',29:'What changes when strength alone varies?',30:'Does the request influence the decision?',31:'Can d1 forecast a proposed edit?',32:'Learning from successful and harmful actions',33:'What changed after online feedback?',34:'Which controller edited most reliably?',35:'Does the edit transfer beyond the scoring prompt?'}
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
def past():
    earlier.setup()
    cols=[]
    for s in earlier.seeds:
        a,b=[earlier.data(k+str(s)) for k in ('native','random')]
        both=(a[:,0]*b[:,0]).astype(bool)
        cols.append([s,int(both.sum()),*[int(row[m,1].sum()) for m in [both,~both] for row in [a,b]]])
    v=earlier.champion
    hit=np.array([r['policies'][v]['strict'] for r in earlier.records[:200]])
    which=[int((earlier.data(k+'2101')[:,0]*hit).sum()) for k in ['native','random']]
    return cols,which
def training():
    global spec,seeds,panel,clean,diagnosis
    spec=read('protocol.json');seeds=spec['seeds']
    check(sha(P/'protocol.json')==read('register.done')['sha'],'Registration')
    diagnosis=past()
    check(diagnosis[1]==[15,21],'Earlier analysis')
    panel=sum([read(f'pair_{n}.gz') for n in range(0,100,5)],[])
    check([t['index'] for t in panel]==spec['train_panel'],'Panel IDs')
    for r in panel:
        check(r['id']==spec['train'][r['index']] and len(r['trials'])==20,'Train split')
        for j in range(0,20,4):
            g=r['trials'][j:j+4]
            check([t['action']['params'][0][10] for t in g]==[-2.,-.7,.45,1.8],'Doses')
            def key(a):return a['layers'],a['up'],a['fine'],a['params'][0][:10]+a['params'][0][11:]
            for t in g:
                check(key(t['action'])==key(g[0]['action']),'Strength comparison')
                checked_trial(r['before'],t)
    clean=read('clean.gz')
    check(len(clean)==32 and all(min(r['before'][:2])>0 for r in clean),'Clean baseline')
    for r in clean:checked_trial(r['before'],r['trial'])
def pairs():
    return [r['trials'][j:j+4] for r in panel for j in range(0,20,4)]
def paired_summary():
    col=pairs()
    return [[label,sum(t[j]['strict'] for t in col),sum(t[j]['harm'] for t in col),sum(t[j]['lost'] for t in col),f"{mean(t[j]['delta']['strength'] for t in col):.3f}"] for j,label in enumerate(['−2.00','−0.70','+0.45','+1.80'])]
def variation():
    return sum(len(set(t['strict'] for t in g))>1 for g in pairs()),sum(len(set(t['harm'] for t in g))>1 for g in pairs())
def setup():
    global ds,lock,cf,zs,adapters,rewards,ablation,log,gen,multi,mmlu,boolean,alltags,val
    training()
    lock=read('freeze3.done');p=read('propose3.done');run=read('evaluate3.done')
    check(sha(P/'actions.gz')==p['actions'] and p['protocol']==lock['protocol']==sha(P/'protocol.json'),'Proposals changed')
    check(sha(P/'propose3.done')==lock['decision'] and sha(P/'freeze3.done')==run['lock'],'Broken lock')
    ds=read('actions.gz');ablation=p['ablation'];alltags=sum([tags(k) for k in names],[])
    check(len(ds)==364 and p['tags']==alltags and all(list(d['arms'])==alltags for d in ds),'Versions')
    check([d['id'] for d in ds[:320]]==spec['cf']+[x[0] for x in spec['zs']]+spec['mq'],'Test IDs')
    check(len(set(spec['cf']+spec['train']+spec['validation']))==680,'CF split leakage')
    norm=lambda x:' '.join(x['subject'].casefold().split())
    ids=set(map(norm,ds[:320]))
    check(len(ids)==320 and not ids.intersection(map(norm,earlier.ds)),'Overlap with M2')
    hist=[]
    for folder in ('phase16','milestone1'):hist.extend(read('../'+folder+'/decisions.json'))
    for f in ['counterfact-ranked-20261213T165909Z/counterfact_candidates.jsonl','counterfact-direct-20261213/fresh_counterfact.jsonl','locality-20261214/counterfact_candidates.jsonl']:
        hist.extend(json.loads(x) for x in (P.parent/f).read_text().splitlines())
    for folder in ['train','val','test','zs']:hist.extend(json.loads(p.read_text()) for p in (P.parent/'phase15'/folder).glob('*.json'))
    check(not ids.intersection(map(norm,hist)),'Historical overlap')
    check(len(set(map(norm,hist+earlier.ds)))==1640,'Historical list')
    check(not set(spec['mmlu']) & set(earlier.spec['mmlu']),'Prior MMLU-Pro overlap')
    check(len({d['id'] for d in ds[320:]})==38,'Validation subject pairing')
    adapters={**read('train3.done')['checkpoints'],**read('online3.done')['checkpoints']}
    check(len(adapters)==15,'Adapters missing')
    for q in adapters.values():check(sha(q['path'])==q['hash'],'Adaptation '+q['path'])
    for f,h in spec['hashes'].items():check(sha(ROOT/'data'/f)==h,'Source '+f)
    rewards=[]
    for s in seeds:
        rows=read(f'reward_{s}.gz')['events']
        for k in 'GH':
            r=[t for t in rows if t['model']==k]
            check([t['index'] for t in r]==spec['online_panel'],'Online subject list')
            for t in r:checked_trial(t['before'],t)
        rewards+=rows
    val=sum([read(f'validation_{j}.gz') for j in range(0,44,4)],[])
    check(len(val)==44 and [r['id'] for r in val]==[r['id'] for r in ds[320:]],'Development alignment')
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
    gen=sum([read(f'gen_{j}.gz') for j in range(0,44,4)],[])
    check([t['index'] for t in gen]==spec['forced']+list(range(300,320)) and all(t['id']==ds[t['index']]['id'] for t in gen),'Generation coverage')
    multi=gen[24:]
    mmlu=read('mmlu3.done');boolean=read('boolq.gz')
    check(sorted(mmlu['ids'])==sorted(spec['mmlu']) and len(set(mmlu['ids']))==70 and set(map(int,mmlu['events']))==set(spec['general']),'MMLU-Pro split')
    check(sorted(boolean['ids'])==list(range(3270)),'BoolQ coverage')
    check({v:sum((x>=.5)==y for x,y in zip(p,boolean['gold'],strict=True)) for v,p in boolean['scores'].items()}==read('bool3.done')['right'],'BoolQ score')
    log=[json.loads(t) for t in (P/'monitor.jsonl').read_text().splitlines() if '"end"' in t]
    for t in log:
        check(int(t['scope']['memory.max'])==5*2**30 and t['scope']['memory.swap.max']=='0','Guard')
    check(set('clean_context train3 online3 propose3 freeze3 evaluate3 language3 mmlu3 bool3 replay3 register context rich_context gather collect3'.split())<={t['end'] for t in log if t['code']==0},'Missing stage')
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
    rng=np.random.default_rng(350028)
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
def intervention(k):
    return [name(k),*[sum(ablation[v][f][m] for v in tags(k)) for f in ('zero','shuffle','position') for m in ('layer','selection')]]
def layers(k):
    return [a['arms'][v]['layers'][0] for v in tags(k) for a in ds[:200]]
def changes(k):
    controls=[a['arms'][v] for v in tags(k) for a in ds[:200]]
    edits=[r['events'][v]['change'][0] for v in tags(k) for j,r in enumerate(cf) if ds[j]['arms'][v]['rank']<=100]
    return [name(k),len(controls),sum(c['up'] for c in controls),layers(k).count(0),len(set(layers(k))),f"{mean(e['delta_l2'] for e in edits):.3f}",f"{mean(e['entries_changed'] for e in edits)/1e6:.2f}"]
def cfgen(k):
    result=[]
    for group in [gen[:24],multi]:
        answers=[(r['events'][tag1(k)]['text'] if k else r['before']) for r in group]
        result.append(sum(starts(ans[0],[ds[r['index']]['new']]) for r,ans in zip(group,answers)))
        if len(group)==24:result.append(sum(starts(ans[1],r['gold']) for r,ans in zip(group,answers)))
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
    return read('bool3.done')['right'][tag1(k) if k else 'base']
def replay():
    checks=read('replay3.done')['checks']
    check(len(checks)==48 and len({(t['index'],t['tag']) for t in checks})==48,'Replay count')
    return sum(all(t[k] for k in ['before','after','change']) for t in checks)
def targets():
    s,h=total('G')[1:3];z=total('G',z=True)[1]
    pp=general('G')[1]
    sa,ha=pred('G')[:2]
    gap=gaps('G','H')[0]
    return [['Strict / 100','≥ 40',f'{s:.1f}',s>=40],['Harmful / 100','≤ 10',f'{h:.1f}',h<=10],
      ['Strict AUROC','≥ 0.75',f'{sa:.3f}',sa>=.75],['Harm AUROC','≥ 0.80',f'{ha:.3f}',ha>=.8],
      ['zsRE strict / 50','≥ 15',f'{z:.1f}',z>=15],['MMLU-Pro change','≥ −1 pp',f'{pp:+.2f} pp',pp>=-1],
      ['G minus H strict','95% lower bound > 0',ci(gap),gap[1]>0]]
def target_table():
    return mdtable(['G · primary version','Target','Measured','Result'],[[*t[:3],'Met' if t[-1] else 'Missed'] for t in targets()])
def write_counts():
    return [sum(r.get(k,0) for r in log)/2**20 for k in ['worker_writes','scope_writes','device_writes']]+[sum(max(r.get('worker_writes',0),r.get('scope_writes',0)) for r in log)/2**20]
def validation():
    setup()
    for k in names:
        for mode in ('selected','forced','free'):
            for z in (True,False):avg(k,mode,z)
        cfgen(k);general(k)
    return f'Milestone 3 verified {len(alltags)*300:,} isolated CounterFact and zsRE measurements from 300 subjects, {len(val)*len(alltags)} validation measurements, 44 generation cases per version and {replay()}/48 exact reload checks.'

def cross(i,j):
    out=[]
    for seed in seeds:
        a=values(i+str(seed if i!='C' else 2101))[:,0]
        b=values(j+str(seed if j!='C' else 2101),'forced')[:,1:4]
        out.append(a[:,None]*b)
    return np.mean(out,axis=0)
def swap_summary():
    lines=[]
    for i in 'GHCA':
        for j in 'GH':
            q=cross(i,j)
            lines.append([i,j,*[f'{x:.1f}' for x in q.sum(0)]])
    return mdtable(['Select','Apply','Strict','Harmful','Lost'],lines)
def forecast_only():
    out=[]
    for k in 'FGH':
        for which in (4,-1):
            rows=[]
            for v in tags(k):
                if which==-1:ids=sorted(range(200),key=lambda i:-ds[i]['arms'][v]['score'])[:100]
                else:ids=sorted(range(200),key=lambda i:-ds[i]['arms'][v]['forecast'][which])[:100]
                rows.append(values(v,'forced')[ids,1:4].sum(0))
            out.append([k,'Strict probability' if which==4 else 'Locked score',*[f'{n:.1f}' for n in np.mean(rows,0)]])
    return mdtable(['Controller','Ranking','Strict','Harmful','Lost'],out)

def components():
    selection=(cross('H','G')-cross('G','G')+cross('H','H')-cross('G','H'))/2
    edit=(cross('G','H')-cross('G','G')+cross('H','H')-cross('H','G'))/2
    rng=np.random.default_rng(350028)
    draws=rng.integers(0,200,(5000,200))
    out=[]
    for label,v in [('Selection',selection),('Edit construction',edit),('Total H minus G',selection+edit)]:
        sample=v[draws].sum(1)
        out.append([label,*[ci(row) for row in np.stack([v.sum(0),*np.quantile(sample,[.025,.975],axis=0)],1)]])
    return mdtable(['H minus G','Strict Δ [95%]','Harmful Δ [95%]','Lost Δ [95%]'],out)


captions={28:'Earlier results split by subject selection',29:'A controlled increase in strength across 500 groups',30:'Where the first proposal landed on 200 subjects',31:'Predicting strict success and damage before editing',32:'Supervised learning over 12 epochs',33:'Online feedback and changes in test performance',34:'CounterFact outcomes at a fixed edit budget',35:'Transfer to new wordings and unrelated questions'}
teal='#00796e';rust='#b64b24';blue='#466ca7';ink='#18344a';gold='#ad851f'
def plot(n):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
      'axes.edgecolor':'#abc0c7','axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.titleweight':'bold','axes.titlepad':12})
    one=n==30
    if n==34:
        fig,panels=plt.subplots(2,2,figsize=(12.3,10.2),layout='constrained')
        ax=panels[0]
    else:fig,ax=plt.subplots(1,1 if one else 2,figsize=(12,4.8 if n<34 else 5.6),layout='constrained')
    def bar(a,x,labels,heading,col,fmt='%.1f',fixed=None):
        y=np.arange(len(labels))
        bars=a.barh(y,x,height=.58,color=col)
        a.set_yticks(y,labels)
        a.invert_yaxis()
        a.tick_params(axis='y',length=0)
        a.set_axisbelow(True);a.grid(axis='x',alpha=.19)
        if n!=34:a.bar_label(bars,fmt=fmt,padding=4)
        else:
            for i,v in enumerate(x):
                a.text(.98,i,f'{v:.1f}',ha='right',va='center',transform=a.get_yaxis_transform(),fontweight='bold')
        mx=max(1,max(x))
        a.set_xlim(min(0,min(x)*1.45-.01),fixed or mx*1.25+.05)
        a.set_title(heading,loc='left',fontsize=11)
    if n==28:
        for j,title in enumerate(['Both selected the subject','Only one selected the subject']):
            y=np.arange(3)
            for q,model,col in [(0,'Pretrained',teal),(1,'Random head',blue)]:
                b=ax[j].barh(y+(q-.5)*.33,[r[2+j*2+q] for r in diagnosis[0]],.29,label=model,color=col)
                ax[j].bar_label(b,padding=4)
            ax[j].set_yticks(y,[f'Seed {s}' for s in seeds])
            ax[j].set_xlim(0,18);ax[j].invert_yaxis();ax[j].legend(frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(0,1.11))
            ax[j].set_title(title);ax[j].set_xlabel('Strict successes from Milestone 2')
    if n==29:
        t=paired_summary()
        for j,head in enumerate(['Strict successes','Harmful edits']):
            bar(ax[j],[x[j+1] for x in t],[x[0] for x in t],head,[teal,rust][j],'%d')
            ax[j].set_xlabel('Events per 500 trials at this strength setting')
            ax[j].set_ylabel('Strength parameter')
    if n==30:
        mat=np.array([[layers(k).count(j)/len(layers(k))*100 for j in range(24)] for k in names])
        im=ax.imshow(mat,cmap='GnBu',aspect='auto',vmin=0,vmax=100)
        ax.set_xticks(range(24));ax.set_yticks(range(8),[name(k) for k in names])
        for (i,j),v in np.ndenumerate(mat):
            if v>=1:ax.text(j,i,f'{v:.0f}',ha='center',va='center',fontsize=9,color='white' if v>60 else ink)
        ax.set_xlabel('Qwen layer · percentages below 1 omitted')
        fig.colorbar(im,ax=ax,label='Share of first choices (%)')
    if n==31:
        keys='ABDEFGH'
        for j,head in enumerate(['Strict success','Any nearby damage']):
            bar(ax[j],[pred(k)[j] for k in keys],[name(k) for k in keys],head,[teal,rust][j],'%.3f',1.12)
            ax[j].axvline(.5,ls='--',color=ink,lw=1);ax[j].set_xlabel('Mean AUROC across seeds · chance = 0.5')
    if n==32:
        for j,title in [(0,'Joint loss'),(2,'Within-subject preference loss')]:
            a=ax[int(j==2)]
            for k,col,label in [('E',blue,'E'),('F',teal,'F'),('X',rust,'H before feedback')]:
                data=np.array([adapters[v]['epochs'] for v in tags(k)])[:,:,j]
                a.plot(range(1,13),data.mean(0),'.-',color=col,label=label)
                a.fill_between(range(1,13),data.min(0),data.max(0),alpha=.11,color=col)
            a.legend(frameon=False);a.set_title(title);a.set_xlabel('Epoch · shading spans three seeds');a.grid(alpha=.2)
    if n==33:
        for k,col in [('G',teal),('H',blue)]:
            lines=np.asarray([t['feedback'] for t in rewards if t['model']==k]).reshape(3,8,12).mean(2)
            ax[0].plot(np.arange(12,97,12),lines.mean(0),'o-',color=col,label=name(k))
        ax[0].legend(frameon=False);ax[0].set_title('Mean reward per 12 training actions')
        ax[0].set_xlabel('Feedback step');ax[0].grid(alpha=.2)
        for j,(col,label) in enumerate([(teal,'Strict'),(rust,'Harmful')]):
            b=ax[1].barh(np.arange(3)+(j-.5)*.35,[total(k)[j+1] for k in 'FGH'],.32,label=label,color=col)
            ax[1].bar_label(b,fmt='%.1f',padding=3)
        ax[1].set_yticks(range(3),[name(k) for k in 'FGH']);ax[1].invert_yaxis();ax[1].margins(x=.22)
        ax[1].set_xlabel('CounterFact · events per 100 selected edits')
        ax[1].legend(frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(0,1))
    if n==34:
        for j,head in enumerate(['Strict successes','Harmful edits']):
            bar(ax[j],[total(k)[j+1] for k in names],[name(k) for k in names],head,[teal,rust][j],fixed=(24,46)[j])
            for y,k in enumerate(names):
                x=[values(v)[:,j+1].sum() for v in tags(k)]
                ax[j].scatter(x,y+(np.arange(len(x))-(len(x)-1)/2)*.13,s=21,zorder=5,color=ink,edgecolor='white',linewidth=.5)
            ax[j].set_xlabel('Mean per 100 edits · dots show individual runs')
        for a,k in zip(panels[1],'GH'):
            x=[]
            for v in tags(k):
                for i,r in enumerate(cf):
                    if ds[i]['arms'][v]['rank']<=100:
                        t=r['events'][v]
                        x.append([r['before'][1],t['after'][1],*values(v)[i,1:3]])
            x=np.asarray(x)
            lo,hi=-18,16
            a.plot([lo,hi],[lo,hi],'--',color='#909caa',lw=1)
            a.axhline(0,color=ink,lw=.8);a.axvline(0,color=ink,lw=.8)
            for mask,col,label in [(x[:,2]+x[:,3]==0,'#9ba8b1','Other'),(x[:,2]>0,teal,'Strict'),(x[:,3]>0,rust,'Harmful')]:
                a.scatter(*x[mask,:2].T,s=17,alpha=.75,color=col,edgecolor='none',label=label)
            a.set(xlabel='Hidden margin before',ylabel='Hidden margin after',xlim=(lo,hi),ylim=(lo,hi))
            a.set_title(name(k)+' · selected edits',loc='left',fontsize=11)
            a.legend(frameon=False,ncol=3,fontsize=8,loc='lower right')
    if n==35:
        bar(ax[0],[total(k,z=True)[1] for k in names],[name(k) for k in names],'zsRE · strict successes per 50 edits',teal)
        diff=[general(k)[1] for k in names]
        bar(ax[1],diff,[name(k) for k in names],'MMLU-Pro · score change',[teal if d>=0 else rust for d in diff],'%+.2f')
        ax[1].set_xlim(-.78,.78);ax[1].axvline(0,color=ink,lw=.9);ax[1].set_xlabel('Percentage points · same 70 questions × 3 edits')
    fig.suptitle(captions[n],fontsize=15,fontweight='bold')
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=132,bbox_inches='tight',pad_inches=.17)
    plt.close(fig)
    return buf.getvalue()


def feedback_table():
    rows=[]
    for k in 'GH':
        for s in seeds:
            t=[q for q in read(f'reward_{s}.gz')['events'] if q['model']==k]
            rows.append([k,s,len(t),sum(q['strict'] for q in t),sum(q['harm'] for q in t),sum(q['action']['up'] for q in t),f"{mean(q['feedback'] for q in t):+.3f}"])
    return rows
def action_examples():
    rows=[]
    for idx in (1,2):
        for i,a in enumerate(values('G2101')):
            if a[0] and a[idx]:
                t=cf[i]['events']['G2101'];q=t['change'][0];act=ds[i]['arms']['G2101']
                rows.append([ds[i]['subject'],ds[i]['id'],'Strict' if idx==1 else 'Harm',str(q['layer'])+' '+q['matrix'],
                    f"{q['strength']:.3f}",f"{q['entries_changed']:,}",f"{cf[i]['before'][1]:+.2f} → {t['after'][1]:+.2f}",int(a[3]),as_pct(act['forecast'][4]),as_pct(act['forecast'][2])])
                break
    return rows
def tab(n):
    if n==28:
        return mdtable(['Seed','Shared','Shared A','Shared B','A only','B only'],diagnosis[0])+'\n\n'+mdtable(['Selection policy','Edit policy','Strict / 100'],[['A','A',diagnosis[1][0]],['B','A',diagnosis[1][1]],['B','B',int(earlier.data('random2101')[:,1].sum())]])
    if n==29:
        table=mdtable(['Strength control','Strict / 500','Harmful / 500','Lost','Mean applied scale'],paired_summary())
        cases=[]
        for i,(r,g) in enumerate((r,r['trials'][j:j+4]) for r in panel for j in range(0,20,4)):
            if len(set(t['strict'] for t in g))>1:
                for t in g:
                    d=t['delta']
                    cases.append([r['id'],str(d['layer'])+' '+d['matrix'],f"{d['strength']:.3f}",f"{d['entries_changed']:,}",f"{r['before'][1]:+.2f} → {t['margins'][1]:+.2f}",t['strict'],t['lost']])
                break
        return table+'\n\nFirst strength group with a change in strict outcome, in collection order.\n\n'+mdtable(['Training ID','Matrix','Scale','Entries','Hidden margin','Strict','Lost'],cases)
    if n==30:
        return mdtable(['Controller','Proposals','Up','Layer 0','Layers used','Mean norm','Mean entries (M)'],[changes(k) for k in names])+'\n\n'+mdtable(['Controller','Zero layer','Zero selection','Shuffle layer','Shuffle selection','Position layer','Position selection'],[intervention(k) for k in 'EFGH'])
    if n==31:
        rows=[]
        for k in 'ABDEFGH':
            p=pred(k)
            rows.append([name(k),*[f'{x:.3f}' for x in p[:4]],*[as_pct(x) for x in p[4:]]])
        return mdtable(['Version','Strict AUC','Harm AUC','Strict Brier','Harm Brier','Pred. strict','Pred. harm','Actual strict','Actual harm'],rows)+'\n\n'+mdtable(['Subject','ID','Event','Matrix','Scale','Entries','Hidden margin','Lost','Pred. strict','Pred. harm'],action_examples())
    if n==32:
        rows=[]
        for v in alltags:
            t=lock['cuts'][v];y=np.array([event(a['before'],a['events'][v]['after']) for a in val])
            rows.append([v,*map(int,y[:32,:2].sum(0)),f"{t['cut']:.3f}",t['kept'],t['clean_edits'],f"{t['reward']:+.2f}"])
        return mdtable(['Policy','Strict / 32','Harmful / 32','Cutoff','Kept / 44','Clean edits / 12','Dev reward'],rows)
    if n==33:
        return mdtable(['Model','Seed','Actions','Strict','Harmful','Up','Mean reward'],feedback_table())+'\n\n'+mdtable(['Contrast','Strict Δ [95%]','Harmful Δ [95%]','Lost Δ [95%]'],[[k+' − '+l,*map(ci,gaps(k,l))] for k,l in [('G','F'),('G','H'),('F','E'),('G','A')]])
    if n==34:
        results='### Selected edits\n\n'+summary()+'\n\n### Forced on the same 200 subjects\n\n'+summary('forced')+'\n\n### With abstention\n\n'+summary('free')
        results+='\n\n### Seed results on selected edits\n\n'+mdtable(['Run','Strict','Harmful','Lost','zsRE strict'],[[v,*map(int,values(v)[:,1:4].sum(0)),int(values(v,z=True)[:,1].sum())] for v in alltags])
        results+='\n\n'+mdtable(['Selected comparison','Strict Δ [95%]','Harmful Δ [95%]','Lost Δ [95%]'],[['G − '+k,*map(ci,gaps('G',k))] for k in names if k!='G'])
        return results+'''\n\n### Exploratory analysis · separate selection from edit construction

Every action was measured on every subject, so we can hold the proposed weight change fixed and vary who chooses the 100 subjects. This diagnostic reuses test data after scoring. It cannot replace the pre-specified comparison.

'''+swap_summary()+'''

Replacing G’s selection with the original Qwen margin ranking from C changes G from 7.7 to 17.7 strict successes and from 15.3 to 22.0 harmful edits. We can also split the H minus G gap into two parts. We swapped the selection rule first and then the edit constructor, repeated the swaps in reverse order and averaged the two contributions. The following table uses **H minus G**, so a positive harm difference means H damaged more facts.

'''+components()+'''

The second check scores the same proposals using only their forecast of strict success. The registered ranking combines success with harm, severity and the layer scorer. Removing those terms raised both success and damage. We did not tune weights or thresholds on these results.

'''+forecast_only()
    if n==35:
        rows=[]
        for k in [None,*names]:
            n,pp,l,g,d=general(k)
            rows.append([name(k) if k else 'Original',boolacc(k),n,f'{pp:+.2f}',l,g,d])
        return '### zsRE · 50 selected edits\n\n'+summary(z=True)+'\n\n### zsRE · abstention allowed\n\n'+summary('free',True)+'\n\n### Greedy generation\n\n'+mdtable(['Model','CF original / 24','CF hidden / 24','MQuAKE direct / 20','Multi-hop cases / 20','Multi-hop prompts / 60'],[[name(k) if k else 'Original',*cfgen(k)] for k in [None,*names]])+'\n\n### Capability checks\n\n'+mdtable(['Model','BoolQ / 3270','MMLU-Pro / 210','Δ pp','Lost','Gained','Unique Qs lost'],rows)+'\n\n'+target_table()
def notes(n):
    if n==28:
        return """We rechecked the earlier 200 CounterFact subjects using the frozen Milestone 2 decisions. The two controllers selected the same subject 193 times across seeds. The pretrained head won 32 strict successes on those shared selections and the random head won 38. For the remaining 107 selections per head the counts were 10 and 25. The table splits successes by shared and exclusive subjects. A and B here refer to their original Milestone 2 checkpoints.

In the first seed we had measured the pretrained controller’s proposed edit for every subject. Using the random head’s selections with those same edits raised the count from 15 to 21. This is a retrospective diagnostic on one seed. We reserved new subjects to test whether the effect repeats."""
    if n==29:
        d=read('collect3.done')
        return f"""We added 2,000 real BF16 interventions on 100 earlier training subjects. Each subject received five groups of four trials. The same layer, matrix, gradient direction parameters and sparsity were retained within each group. The strength setting varied. One group used an up-projection. Four used down-projections covering early, middle and late layers. Every trial restored the original tensor exactly.

There were {d['strict']} strict successes and {d['harm']} harmful actions. On {d['paired']} subjects at least one action worked and another failed. The registered expansion rule called for more training cases only below 20 such subjects. Changing strength alone changed strict success in **{variation()[0]} of 500 groups** and harm in **{variation()[1]}**. These are training examples.

We retained 1,600 earlier randomized trials from 400 training subjects. We also reversed the request for 20 training and 12 validation cases whose original answers already won on both wordings. These clean controls were used to teach or check abstention. The reference for doing nothing has zero edit reward. A case with no success among the sampled actions may still admit a better edit."""
    if n==30:
        return """Versions E–H read four d1 representations of the request, subject and relation, original association and requested association. The additional three channels used scaled 8-bit storage. The d1 transformer reads those channels together with 24 Qwen layer markers, each derived from 52 activation, gradient and position features. The encoder stayed frozen. The trainable parameters include a rank-eight adaptation in the last decision block, scoring layers, a projection and control outputs.

Qwen supplies activations and gradients. d1 chooses a layer, matrix, direction controls, sparsity and strength. A fixed mathematical executor constructs and applies a rank-one update. The model works within these constraints.

On G, removing request vectors changed 93 of 600 first-layer choices. With the intact request G still chose layer 0 on 443 proposals. H chose layer 0 on 215. Both used up-projections in fewer than 4% of proposals. The heatmap shows layer choices on all proposals. Norm and entry counts use selected edits only. For the second table we removed all request vectors, shuffled them within the test panel, or zeroed the standardized layer index. Each pair of columns counts changed layer decisions and changed membership in the selected half across 600 proposals. A changed decision does not establish better accuracy."""
    if n==31:
        return """E predicts outcomes from the d1 layer representation. F–H also take the proposed action as input. The model forecasts source and rephrase wins, any damage, fraction of neighbors lost and strict success. It refines continuous parameters twice by following its predicted utility, with no trial edit on Qwen. Discrete layers and matrices come from the model. We recorded the initial and revised controls of the chosen layer.

We used all 200 proposals per run for forecasting. The table averages AUROC and squared probability error (Brier score) across seeds. A value of 0.5 for AUROC indicates chance ranking. Lower Brier scores are better. G’s strict ranking AUROC reached 0.612, while the harm ranking remained at 0.548. On average it forecast 6.4% harm on forced edits and measured 18.2%. This underestimation matters when using the forecasts to decide whether to act. C produces no probabilities. The examples show the first selected strict success and harmful edit for G, seed 2101, where present. Positive hidden margins favor the requested answer."""
    if n==32:
        return """E and F used a pretrained d1 decision head. We trained an otherwise matched randomly initialized head as the starting point for H. Each used the same three seeds, 12 epochs, randomly ordered minibatches, a preference loss, outcome prediction and imitation of successful controls. We oversampled repeated interventions. The inaction alternative was included during preference training. A decreasing training loss alone cannot establish generalization.

We scored each policy’s actual proposal on 32 development requests and 12 clean controls. Six validation subjects occur with both request directions, so these 44 observations cover 38 subjects. The validation cutoff maximized two points per strict success, minus one per harmful edit, 0.18 per lost neighbor and 0.06 per action. Ties favored fewer actions. The tags combine the version letter and seed. Kept includes the clean controls. The fixed-budget test below uses the ordering of test scores independently of this cutoff."""
    if n==33:
        return f"""G continued from F. H continued from its randomly initialized counterpart after identical supervised training. Each received 96 fresh feedback steps per seed on the same training subjects, for 576 online actions. Each step sampled an action, applied it to Qwen, measured the reward and restored Qwen. The gradient update used the reward relative to the predicted outcome plus supervised feedback on the five prediction targets.

The selected G minus F difference in strict successes was **{ci(gaps('G','F')[0])}** per 100 edits. G minus H was **{ci(gaps('G','H')[0])}**. Both intervals for the change in strict success and harm from F to G include zero. The first comparison tests the additional feedback schedule. The second compares decision-head initialization after training. The random control shares the pretrained request encoder."""
    if n==34:
        return f"""Every controller proposed an edit for the same 200 new CounterFact subjects. The original model won on 0.0% of source prompts, 12.0% of hidden rephrases, 87.3% of neighbors and 60.6% of prefixed neighbors. In the scatterplots each point represents a subject and seed. Values above the diagonal moved toward the requested answer. Winning the rephrase alone does not qualify as strict. We froze all actions before validation, then locked the cutoffs before the test measurements. No hidden benchmark answers or post-edit probes were used for test decisions. All subjects were evaluated in isolation. The three tables report 100 selected edits, 200 forced edits and the validation cutoff. Rates include skipped subjects at their original values.

Strict success requires a win over the old completion on the source, a newly won hidden rephrasing and no previously correct hidden neighbor lost. Harmful means at least one such loss. Lost counts individual answers. Each subject has eight hidden neighbors and eight CounterFact+ prompts prefixed with the requested fact. These preference tests compare mean log probability per token. Batching the CounterFact+ and ordinary prompts together changed the original margins by up to 0.1875 log-probability units on the four diagnostic cases, with no change to which completion won in 40 comparisons. Each edit was scored against the same batching before and after.

The 320 fresh test names across CounterFact, zsRE and MQuAKE had no matches among 1,640 historical names after normalizing case and whitespace. Aliases may still overlap. We screened CounterFact for compatible token boundaries and a losing source answer. We screened zsRE for an incorrect source completion. The resulting panels are conditional samples.\n\nThe primary comparison is G minus H. Forcing both to edit all 200 subjects gave **{ci(gaps('G','H','forced')[0])}** as the difference in strict successes per 200. Paired intervals use 5,000 subject resamples holding decisions fixed after averaging over seeds. They describe subject variation. No multiple-comparison correction was applied to secondary contrasts. A, B and D retain their earlier trained checkpoints. C is deterministic with a neutral layer-0 update and ranks cases by the original source margin."""
    if n==35:
        return f"""zsRE uses the same policy scores, with 50 selected from 100 new questions. Strict requires all requested tokens correct on both wordings, newly correct on the hidden wording and preservation of previously correct locality tokens. Source, rephrase and locality are mean per-case token accuracies with the reference prefix supplied. Hidden first token is the accuracy before seeing any of the answer. B was the only version with a strict success at the matched budget. Its seed counts were 0, 2 and 1, covering two distinct subjects. G failed to make the first token correct on the selected hidden prompts. Even across all 100 forced proposals, G had zero strict successes.

For generation, seed 2101 was forced to edit 24 common CounterFact subjects and 20 single-edit MQuAKE-CF-3k-v2 cases. We greedily decoded up to 12 tokens. Answers must begin with the target at a word boundary, ignoring case and leading space. Multi-hop matches accept published aliases. Any of the three multi-hop prompts can qualify a case. G generated a matching answer on one hidden CounterFact rephrasing and no source prompt. On MQuAKE it matched two direct targets. No policy generated an accepted multi-hop answer on any of the 60 prompts.

We scored the d1 head on 3,270 BoolQ development examples using the shared frozen encoder. G answered 2,420 correctly, compared with 2,409 for the original head and 2,023 for H. H uses a randomized decision head and was never trained on BoolQ in this study. Its editing results and its ability to answer text questions are separate measurements. C and D bypass d1 and have no separate BoolQ score. MMLU-Pro used zero-shot answer-letter scoring on 70 fresh questions, five per category, repeated after each of three common isolated edits. We report distinct questions lost separately. These checks use the first seed. G scored 91 of 210 MMLU-Pro responses after editing, compared with 90 before. All three lost responses involved the same question. The net gain of one is too small to support a claim of improved general knowledge. The results are local evaluations on published datasets with custom splits and scoring rules. They cannot be read as official leaderboard scores.

A fresh Qwen load reproduced {replay()}/48 exact checks of both scores and weight-change statistics. Replays assess repeatability on the same cases."""

def lead():
    return "d1-Omni changed Qwen’s answer preferences, but its pretrained decision head gave up successful edits to reduce damage. With feedback training, it averaged 7.7 strict successes and 15.3 harmful edits per 100 selections. The matched random-head control averaged 16.7 and 25.3."
def headline():
    return """**On 200 fresh CounterFact subjects, G made fewer successful edits and caused less damage than H.** Both controllers used the same pretrained d1 request encoder, architecture, supervised labels, feedback subjects and training schedule. G started with the pretrained decision head. H started with the same type of head initialized randomly. The frozen comparison included three seeds. Each controller chose its own 100 subjects.

G averaged **7.7 strict successes** and **15.3 harmful edits**. H averaged **16.7** and **25.3**. G minus H was −9.0 [−14.0, −4.7] for strict successes and −10.0 [−17.0, −3.0] for harmful edits. G lost 25.3 individual nearby answers and H lost 54.0. C, the fixed layer-0 control that selects by source margin, reached 17 strict successes and 22 harmful edits. The small difference in success between C and H is descriptive.

**The decision to edit still matters.** G had 22.7 strict successes across all 200 proposals. Its top half contained 7.7 and its lower half contained 15.0. A retrospective swap using C’s selected subjects with G’s weight changes reached 17.7 successes, with harm rising to 22.0. This comparison suggests a test for a future split. We kept the original benchmark decisions unchanged."""
def conclusion():
    return """**Pretraining and feedback.** We found a measurable tradeoff. G lost fewer neighboring answers than H but also succeeded less often. G met one of the seven study targets, preservation of the sampled MMLU-Pro score. Its BoolQ performance was close to the original d1 head and well above H on that task. Online feedback gave no clear improvement over F at the fixed budget. The learned predictors underestimated harm. G remained concentrated on early layers, even though its decisions responded to the richer request.

**Selection and construction.** Unlike the earlier single-seed diagnostic, this study measured every controller’s proposal on all 200 subjects. In a retrospective comparison, switching from G to H added nine strict successes per 100. Averaging across both orders of the swap attributed 3.3 of those to which requests were selected and 5.7 to the proposed edits. H’s proposed edits also accounted for most of its additional damage. These comparisons are conditional on these trained systems.

**Scope.** The executor still uses Qwen gradients and a constrained rank-one operation. CounterFact measures preference for requested counterfactual answers. We saw no evidence that the selected d1 controller improved general capabilities. The small transfer panels and cutoffs chosen on only 44 development requests limit generalization.

**Next experiment.** Hold the constructor fixed. On new training subjects, learn separate estimates for strict success and the risk of harm, calibrate on a larger independent development panel, and compare the resulting selection against source margin alone at the same damage budget. Keep the current test set for auditing only."""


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
        parts=['<p><a href="runs/milestone3/actions.gz">All locked proposals</a>']
        if i<300:
            parts.append(f' · <a href="runs/milestone3/cf_{i//5*5}.gz">Full raw outcome</a></p>')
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

The sampled worker and cgroup write totals were {worker:.2f} and {scope:.2f} MiB. They overlap. The guard charges the larger measure per stage, totaling {charge:.2f} MiB against a 48 MiB budget, with a 12 MiB limit per stage. The device-wide change was {device:.1f} MiB from all processes during these stages. These samples exclude publication and can miss writes between readings. The notebook and report have a separate combined publication budget of 40 MiB.

[Protocol](runs/milestone3/protocol.json) · [Decision lock](runs/milestone3/propose3.done) · [All proposals](runs/milestone3/actions.gz) · [Validation thresholds](runs/milestone3/freeze3.done) · [All run files](runs/milestone3/) · [Hardware log](runs/milestone3/monitor.jsonl) · [Reload results](runs/milestone3/replay3.done)

[Guard](milestone3_guard.py) · [Inputs](milestone3.py) · [Paired edits](milestone3_train.py) · [Policy](milestone3_policy.py) · [Evaluation](milestone3_test.py) · [Analysis](milestone3_results.py)

Benchmark sources include [CounterFact and zsRE](https://rome.baulab.info/data/dsets/), [MQuAKE v2](https://github.com/princeton-nlp/MQuAKE), [BoolQ](https://github.com/google-research-datasets/boolean-questions) and [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro). No original model checkpoint was overwritten."""
def manifest():
    files=list(ROOT.glob('milestone3*.py'))+[p for p in P.rglob('*') if p.is_file()]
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
    def md(text):return new_markdown_cell(text,metadata=dict(dwsp_m3_kind='narrative'))
    def block(k,count):
        out=[new_output('display_data',data={m:t},metadata={}) for m,t in outputs(k)]
        return new_code_cell("from milestone3_results import present\npresent("+repr(k)+")",outputs=out,execution_count=count,metadata={'dwsp_m3_kind':str(k)})
    toc=' · '.join(f'[{n}](#phase-{n})' for n in titles)
    models=mdtable(['ID','Controller'],[[k,spec['versions'][k]] for k in names])
    cells=[md('<a id="m3-index"></a>\n## Milestone 3 results · Predicting the consequences of edits\n\n'+headline()+'\n\n'+target_table()+'\n\n'+models+'\n\n'+checks+'\n\n**Phases** '+toc+' · [Traces](#m3-traces) · [Run log](#m3-resources)')]
    for n in titles:
        cells.extend([md(f'<a id="phase-{n}"></a>\n## Phase {n} · {titles[n]}\n\n'+notes(n)+'\n\n[Milestone 3 index](#m3-index)'),block(n,n-27)])
    cells.extend([md("""<a id="m3-traces"></a>
## Decisions and observed changes

A rank of 100 or less on CounterFact or 50 or less on zsRE means the policy selected this case. Free shows the validation cutoff decision. All original and revised controls are linked. We measured every proposal independently. Hidden shows the rephrase preference margin on CounterFact and teacher-forced token accuracy on zsRE. Strict is a binary indicator."""),block('traces',9),md('<a id="m3-resources"></a>\n## Run log and programs'),block('resources',10)])
    code=''.join('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>' for p in sorted(ROOT.glob('milestone3*.py')))
    cells.append(new_code_cell("from pathlib import Path\nimport html\nfrom IPython.display import HTML, display\nfor p in sorted(Path('.').glob('milestone3*.py')):\n    display(HTML('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>'))",outputs=[new_output('display_data',data={'text/html':code})],execution_count=11,metadata={'dwsp_m3_kind':'programs','dwsp_inputs':manifest()}))
    cells.append(md('## Milestone 3 conclusion\n\n'+conclusion()+'\n\n[Milestone 3 index](#m3-index) · [Project contents](#contents)'))
    return cells
def verify_section(book):
    status=validation()
    cells=[c for c in book['cells'] if c['metadata'].get('dwsp_milestone')==3]
    blocks={c['metadata'].get('dwsp_m3_kind'):c for c in cells if c['cell_type']=='code'}
    for f,h in blocks['programs']['metadata']['dwsp_inputs'].items():check(sha(ROOT/f)==h,'Evidence changed '+f)
    for n in titles:check(''.join(blocks[str(n)]['outputs'][0]['data']['text/markdown'])==tab(n),'Phase '+str(n))
    check(''.join(blocks['traces']['outputs'][0]['data']['text/html'])==trace_html(),'Trace mismatch')
    return status
if __name__=='__main__':
    import master_notebook as mn
    if sys.argv[1:]==['--append']:
        check(sha(mn.MASTER)==oldsha,'Original master changed')
        cells=make_cells()
        verify_section(mn.extended(mn.read(mn.MASTER),3,'milestone-03','Predicting the consequences of edits',cells))
        mn.append_section(3,'milestone-03','Predicting the consequences of edits',cells)
    if sys.argv[1:] in (['--append'],['--check']):
        print(verify_section(mn.read(mn.MASTER)))
    else:print(validation())

