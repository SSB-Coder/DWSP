"""Read-only Milestone 2 analysis. Compiles from locked predictions and recorded scores."""
from pathlib import Path
from statistics import mean
from collections import Counter
import math,html,hashlib,base64,io,json,gzip,re,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
P=ROOT/'runs/milestone2'
def get(file):
    f=P/file
    return json.loads(gzip.decompress(f.read_bytes()) if f.suffix=='.gz' else f.read_bytes())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def check(ok,desc):
    if not ok:raise ValueError(desc)
def outcome(a,b):
    lost=sum(x>0 and y<=0 for x,y in zip(a[2:10],b[2:10],strict=True))
    return np.array([int(b[0]>0 and b[1]>0 and a[1]<=0 and not lost),int(lost>0),lost,int(b[0]>0),int(b[1]>0),sum(x>0 for x in b[2:10])])
def zscore(a,b):
    lost=sum(x and not y for x,y in zip(a[2],b[2],strict=True))
    return np.array([int(all(b[0]) and all(b[1]) and not all(a[1]) and not lost),int(lost>0),lost,*map(mean,b)])
def as_pct(v):return f'{v*100:.1f}%'
def auroc(label,pred):
    yes=pred[label==1];no=pred[label==0]
    if not len(no)*len(yes):return float('nan')
    return float(((yes[:,None]>no)+.5*(yes[:,None]==no)).mean())
def starts(text,targets):
    t=text.lstrip().casefold()
    return int(any(re.match(re.escape(v.strip().casefold())+r'(?!\w)',t) for v in targets if v.strip()))
def mdtable(columns,rows):
    def line(row):return '| '+' | '.join(str(x).replace('|','&#124;') for x in row)+' |'
    return '\n'.join([line(columns),line(['---']+['---:']*(len(columns)-1)),*map(line,rows)])
def interval(x):
    lo,hi=np.quantile(x,[.025,.975])
    return f'[{lo:+.1f}, {hi:+.1f}]'
def shortlabel(tag):
    for seed in seeds:tag=tag.replace(str(seed),'')
    return {'native':'Supervised d1','noRequest':'No request','shuffleRequest':'Shuffled request','random':'Random head','numbers':'Numerical only','basic':'36 features','rotate':'Rotated layers','oldF':'Previous F','bandit':'Offline bandit','preserve':'Preservation','online':'Online bandit'}[tag]
def setup():
    global spec,lock,ds,champion,seeds,choices,tags,transfer,records,monitor,updates,focus
    spec=get('protocol.json');lock=get('freeze2.done');ds=get('decisions.gz')
    seeds=spec['seeds'];champion=lock['champion'];focus=lock['best']
    tags=lock['models']
    check(sha(P/'decisions.gz')==lock['digest'] and sha(P/'protocol.json')==lock['protocol']==get('register.done')['sha'],'Locked inputs')
    check(len(ds)==320 and [r['id'] for r in ds]==spec['cf']+[z[0] for z in spec['zs']]+spec['mq'],'Subject order')
    check(len(set(spec['cf']+spec['train']+spec['validation']))==680,'Split overlap')
    # Normalized subject-level cross-check treats spelling variants as distinct entities.
    older=[]
    for folder in ('phase16','milestone1'):
        older.extend(get('../'+folder+'/decisions.json'))
    for f in ['counterfact-ranked-20261213T165909Z/counterfact_candidates.jsonl','counterfact-direct-20261213/fresh_counterfact.jsonl','locality-20261214/counterfact_candidates.jsonl']:
        older.extend(json.loads(v) for v in (P.parent/f).read_text().splitlines())
    for folder in ['train','val','test','zs']:
        older.extend(json.loads(p.read_text()) for p in (P.parent/'phase15'/folder).glob('*.json'))
    def names(rows):return {' '.join(x['subject'].casefold().split()) for x in rows}
    check(len(names(ds))==320 and not names(older)&names(ds),'Historical subject overlap')
    check(len(names(older))==1320,'Historical subject list changed')
    updates=get('online.gz')
    check(len(updates)==192,'Online training ledger')
    for row in updates:
        check(row['id'] in spec['train'] and list(outcome(row['before'],row['margins'])[:3])==[row[k] for k in ('strict','harm','lost')],'Feedback mismatch')
    records=[]
    hashes=get('evaluation.done')['digest']
    for offset in range(0,300,5):
        name=f'outcome_{offset}.gz'
        check(sha(P/name)==hashes[offset//5],'Changed measurement '+name)
        records.extend(get(name))
    check(len(records)==300 and all(r['id']==d['id'] for r,d in zip(records,ds)),'Measurements in incorrect order')
    choices=['native','random','noRequest','shuffleRequest','rotate','numbers','basic','bandit','preserve','online']
    transfer=['native','bandit','preserve','online']
    for i,r in enumerate(records[:200]):
        for v,q in r['policies'].items():
            check(list(outcome(r['before'],q['after'])[:3])==[q[k] for k in ('strict','harm','lost')],'Mismatch '+str(i)+v)
    monitor=[json.loads(x) for x in (P/'monitor.jsonl').read_text().splitlines() if '"end"' in x]
def variants(kind):
    return [kind+str(s) for s in seeds] if kind!='oldF' else ['oldF']
def data(tag,mode='matched',zs=False):
    indexes=range(200,300) if zs else range(200)
    fn=zscore if zs else outcome
    rows=[]
    for i in indexes:
        r=records[i];a=r['before']
        yes=ds[i]['arms'][tag][mode]
        if yes:check(tag in r['policies'],f'Unmeasured action {tag} / {i}')
        b=r['policies'][tag]['after'] if yes else a
        rows.append([int(yes),*fn(a,b)])
    arr=np.array(rows)
    if mode=='matched':check(arr[:,0].sum()==len(arr)/2,'Budget')
    return arr
def average(kind,mode='matched',zs=False):
    return np.mean([data(tag,mode,zs) for tag in variants(kind)],axis=0)
def summary(kind,mode='matched',zs=False):
    a=average(kind,mode,zs)
    return [shortlabel(kind),*[f'{n:.1f}' for n in a[:,:4].sum(0)],*[as_pct(n) for n in a[:,4:].mean(0)/[1,1,1 if zs else 8]]]


def comparisons():
    rng=np.random.default_rng(271016)
    draws=rng.integers(0,200,(5000,200))
    out=[]
    for b,a in [('native','random'),('native','numbers'),('native','noRequest'),('native','shuffleRequest'),('native','rotate'),('native','basic'),('bandit','native'),('preserve','native'),('online','native'),(focus,'oldF')]:
        gap=(average(b)-average(a))[:,1:4]
        samples=gap[draws].sum(axis=1)
        out.append([shortlabel(b)+' − '+shortlabel(a),*[f'{v:+.1f} {interval(samples[:,i])}' for i,v in enumerate(gap.sum(0))]])
    return out

def forecast():
    rows=[]
    for i,r in enumerate(records[:200]):
        a=r['before'];event=r['policies'][champion];b=event['after']
        y=np.array([float(b[0]>0),float(b[1]>0),event['harm'],event['lost']/8,event['strict']])
        rows.append([ds[i]['arms'][champion]['forecast'],y])
    pred,y=np.array(rows).transpose(1,0,2)
    measures=[]
    for k,label in enumerate(['Original win','Hidden win','Any harm','Loss fraction','Strict success']):
        true=y[:,k];est=pred[:,k]
        measures.append([label,as_pct(true.mean()),as_pct(est.mean()),'—' if k==3 else f'{auroc(true,est):.3f}',f'{((true-est)**2).mean():.4f}',f'{abs(true-est).mean():.3f}'])
    return measures,pred,y

def alternative():
    info=get('baselines.done')
    check(info['cases']==lock['comparison'],'Baseline panel changed')
    from collections import defaultdict
    stats=defaultdict(list)
    for i in info['cases']:
        row=get(f'baseline_{i}.gz')
        check(row['id']==ds[i]['id'] and row['before']==records[i]['before'],'Different baseline')
        for method,v in {**row['edits'],**{tag:records[i]['policies'][tag] for tag in [champion,'oldF']}}.items():
            e=outcome(row['before'],v['after'])
            check(e[:3].tolist()==[v[k] for k in ('strict','harm','lost')],'Baseline score mismatch')
            stats[method].append(e)
    names={champion:'d1 · '+champion,'oldF':'Previous F','FT':'Direct SGD','LoRA':'LoRA rank 4','rankOne':'Fitted rank one','distributed':'Distributed residual','nullSpace':'Null-space projection','gradientMap':'Learned gradient map'}
    out=[]
    for tag,name in names.items():
        r=np.array(stats[tag]);check(len(r)==24,'Baseline sample')
        out.append([name,*r[:,:3].sum(0).tolist(),as_pct(r[:,3].mean()),as_pct(r[:,4].mean()),as_pct(r[:,5].sum()/192)])
    return out

def transfer_tests():
    mq=get('multi.gz')
    check([r['id'] for r in mq]==spec['mq'],'MQuAKE IDs')
    data=[]
    for kind in ['before','after']:
        one=[starts(row[kind]['single'][0],[row['new']]) for row in mq]
        many=[[starts(t,row['gold']) for t in row[kind]['text']] for row in mq]
        data.append([sum(one),sum(any(r) for r in many),sum(map(sum,many))])
    free=np.array([[[starts(t,[ds[i]['new']]) for t in tests] for tests in [records[i]['greedy'],records[i]['policies'][champion]['greedy']]] for i in lock['greedy']])
    b=get('boolq.gz')
    check(sorted(b['ids'])==list(range(3270)),'BoolQ IDs')
    acc={v:sum((p>=.5)==y for p,y in zip(prob,b['gold'],strict=True)) for v,prob in b['scores'].items()}
    check(acc==get('boolcheck.done')['right'],'BoolQ mismatch')
    m=get('external.done')
    check(sorted(m['ids'])==sorted(spec['mmlu']) and len(set(m['ids']))==70 and set(map(int,m['after']))==set(lock['general']),'MMLU-Pro sample')
    base=np.array(m['base'])==m['gold'];after=np.array(list(m['after'].values()))==m['gold']
    check(after.shape==(3,70),'MMLU-Pro predictions')
    check([[m['ids'][k] for k in np.where(base&~x)[0]] for x in after]==[[4882]]*3,'Check shared error')
    check(sum((p>=.5)!=(q>=.5) for p,q in zip(*b['scores'].values()))==11,'BoolQ changes')
    check(data==[[0,0,0],[4,0,0]] and not np.any(free),'Free responses')
    before_after=[['CounterFact generated · original',24,*free[:,:,0].sum(0).tolist()],
                  ['CounterFact generated · hidden',24,*free[:,:,1].sum(0).tolist()],
                  ['MQuAKE · direct target',20,data[0][0],data[1][0]],['MQuAKE · any wording',20,data[0][1],data[1][1]],
                  ['MQuAKE · individual prompts',60,data[0][2],data[1][2]],['BoolQ · d1 head',3270,acc['base'],acc[champion]],
                  ['MMLU-Pro · repeated responses',210,int(base.sum()*3),int(after.sum())]]
    return before_after,100*(after.mean()-base.mean()),int((base&~after).sum()),int((~base&after).sum())

def counts():
    result=[]
    for method in ['oldF','native','bandit','preserve','online']:
        actions=[r['arms'][v] for r in ds[:200] for v in variants(method)]
        vals=[part for row in actions for part in row['layers']]
        edits=[row['policies'][v]['change'] for i,row in enumerate(records[:200]) for v in variants(method) if ds[i]['arms'][v]['matched']]
        result.append([shortlabel(method),len(actions),sum(a['layers'][0]==0 for a in actions),len(set(vals)),
                       sum(a['up'] for a in actions),sum(len(a['layers'])>1 for a in actions),
                       f"{mean(sum(t['entries_changed'] for t in e) for e in edits)/1e6:.2f}",
                       f"{mean(sum(t['delta_l2']**2 for t in e)**.5 for e in edits):.3f}"])
    return result
def plus(tag):
    n=[0,0]
    for i,r in enumerate(records[:200]):
        before=r['plus']
        after=r['policies'][tag]['plus'] if ds[i]['arms'][tag]['matched'] else before
        check(len(before)==len(after)==8,'CounterFact+')
        n[0]+=sum(x>0 for x in before);n[1]+=sum(x>0 for x in after)
    return [as_pct(v/1600) for v in n]
def summary_table(types,mode='matched',zs=False):
    return mdtable(['Policy','Edits','Strict','Harmful','Lost','Source','Rephrase','Locality' if zs else 'Nearby'],[summary(t,mode,zs) for t in types])
def resource_table():
    rows=[]
    for r in monitor:
        scope=r['scope']
        check(int(scope['memory.max'])==5*2**30 and scope['memory.swap.max']=='0','Memory cap')
        events=dict(s.split() for s in scope['memory.events'].splitlines())
        rows.append([r['end'],r['code'],f"{r['seconds']/60:.2f}",r['peak'],r['breaks'],f"{int(scope['memory.peak'])/2**30:.2f}",events['oom_kill']])
    lines=[json.loads(x) for x in (P/'monitor.jsonl').read_text().splitlines()]
    first=next(r for r in lines if r.get('start')=='evaluation')
    partial=[r for r in lines if r.get('stage')=='evaluation' and r['time']<1797409748][-1]
    rows.insert(6,['evaluation · saved 185','paused',f"{(partial['time']-first['time'])/60:.2f}",partial['peak'],partial['breaks'],'—','—'])
    return rows
def replay():
    checks=get('confirm.done')['checks']
    check(len(checks)==30,'Reload test')
    return sum(t['before']==t['after']==0 and t['sameChange'] for t in checks)
def validation():
    setup()
    x=alternative();e=transfer_tests()
    check(focus=='native' and champion=='native2101' and len(tags)==31,'Unexpected selection')
    for name,h in spec['hashes'].items():
        check(sha(ROOT/'data'/name)==h,'Dataset changed '+name)
    for cp in [*get('train.done')['checkpoints'].values(),*get('online.done')['checkpoints'].values(),get('gradient_map.json')]:
        check(sha(cp['path'])==cp['hash'],'Adaptation changed '+cp['path'])
    for mode in ['matched','natural']:
        for k in choices+['oldF']:average(k,mode)
        for k in transfer+['oldF']:average(k,mode,True)
    check(set(v['end'] for v in monitor if v['code']==0)>={'register','context','gather','train','online','freeze2','evaluation','external','boolcheck','baselines','confirm'},'Incomplete stages')
    for i,r in enumerate(records[200:]):
        for method in ['oldF']+transfer:
            for v in variants(method):
                c=ds[i+200]['arms'][v]
                check(not c['natural'],'Unexpected free transfer action')
                if c['matched']:
                    check(not any(r['policies'][v]['after'][k][0] for k in [0,1]),'Unexpected first token')
    raw=sum(len(t['policies']) for t in records)
    return f"Milestone 2 verified {raw:,} isolated policy measurements, 24 baseline cases, 20 multi-hop cases and {replay()}/30 exact reloads."


titles={20:'Does pretrained d1 contribute?',21:'What changes when d1 sees more evidence?',22:'Can the controller predict consequences?',23:'Where did the controller actually write?',24:'Does reinforcement improve the policy?',25:'Does the change transfer?',26:'How do other editors compare?',27:'How much confidence do we have?'}
captions={20:'CounterFact · matched budgets and three training seeds',21:'Layer concentrations across 200 new subjects per seed',22:'Forecast reliability on 200 locked first-choice proposals',23:'Weight changes and answer preferences on CounterFact',24:'Training curves and independent test outcomes',25:'Token accuracy and exact corrections on zsRE',26:'Forced edits on the identical 24 subjects',27:'Paired uncertainty in the changes in success and harm'}
TEAL='#00796e';RUST='#bb4e28';NAVY='#18344a';BLUE='#4a6fbc';GOLD='#b18c1e'
def plot(n):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
       'axes.spines.left':False,'axes.edgecolor':'#9cafb2','text.color':NAVY,'axes.labelcolor':NAVY,
       'axes.titleweight':'bold','axes.titlepad':12,'xtick.color':NAVY,'ytick.color':NAVY})
    def horizontal(ax,names,v,heading,color):
        x=np.array(v)
        ax.grid(axis='x',alpha=.23)
        ax.set_axisbelow(True)
        bars=ax.barh(names,x,height=.58,color=color,alpha=.93)
        if n!=20:ax.bar_label(bars,fmt='%.1f',padding=4)
        ax.set_xlim(0,max(x.max(),1)*1.25+1)
        ax.invert_yaxis()
        ax.set_title(heading,loc='left',fontsize=11)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis='y',length=0)
    if n in (20,26):
        fig,axes=plt.subplots(1,2,figsize=(11.4,4.6),layout='constrained')
        if n==20:
            kinds=choices[:6]
            labels=[shortlabel(t) for t in kinds]
            vals=np.array([[data(v)[:,1:3].sum(0) for v in variants(t)] for t in kinds])
        else:
            labels=[r[0] for r in alternative()]
            vals=np.array([r[1:3] for r in alternative()])[:,None,:]
        for i,(ax,col,title) in enumerate(zip(axes,[TEAL,RUST],['Strict successes','Harmful edits'])):
            horizontal(ax,labels,vals[:,:,i].mean(1),title,col)
            if n==20:
                right=vals[:,:,i].max()*1.13
                ax.set_xlim(0,right*1.1)
                for r,avg in enumerate(vals[:,:,i].mean(1)):
                    ax.text(right,r,f'{avg:.1f}',va='center',ha='right',color=NAVY,fontweight='bold')
                for j in range(3):ax.scatter(vals[:,j,i],np.arange(len(labels))+(j-1)*.13,color=NAVY,s=21,zorder=5,edgecolor='white',linewidth=.55)
                ax.set_xlabel('Mean per 100 edits  •  dots show individual seeds')
            else:ax.set_xlabel('Edits out of 24')
    elif n==21:
        fig,ax=plt.subplots(figsize=(11.6,4.4),layout='constrained')
        kinds=['basic','native','random','numbers','bandit','online','oldF','rotate']
        matrix=np.array([[mean(a['arms'][v]['layers'][0]==j for v in variants(k) for a in ds[:200])*100 for j in range(24)] for k in kinds])
        im=ax.imshow(matrix,aspect='auto',cmap='GnBu',vmin=0,vmax=100)
        ax.set_yticks(range(len(kinds)),[shortlabel(k) for k in kinds])
        ax.set_xticks(range(24));ax.set_xlabel('Qwen layer number')
        for (i,j),p in np.ndenumerate(matrix):
            if p>=.5:ax.text(j,i,f'{p:.0f}',ha='center',va='center',fontsize=9,color='white' if p>60 else NAVY)
        fig.colorbar(im,ax=ax,label='Share of first choices (%)')
    elif n==22:
        fig,axes=plt.subplots(1,2,figsize=(10.6,4.2),layout='constrained')
        _,pred,y=forecast()
        for ax,k in zip(axes,[4,2]):
            col=TEAL if k==4 else RUST
            bins=np.array_split(np.argsort(pred[:,k]),5)
            est=np.array([pred[idx,k].mean() for idx in bins])
            obs=np.array([y[idx,k].mean() for idx in bins])
            ax.plot(est,'o-',lw=2,color=BLUE,label='Forecast')
            ax.plot(obs,'o-',lw=2,color=col,label='Observed')
            ax.set_xticks(range(5),['Low','2','3','4','High']);ax.set_ylim(0,max(.25,max(est)*1.25,max(obs)*1.25))
            ax.set_xlabel('Predicted probability group · 40 cases each')
            ax.set_ylabel('Fraction of cases');ax.grid(axis='y',alpha=.25);ax.legend(frameon=False)
            ax.set_title(['Any nearby loss','Strict success'][k==4],loc='left')
    elif n==23:
        fig,(ax,score)=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        changes=np.array([[records[i]['before'][1],records[i]['policies'][v]['after'][1],records[i]['policies'][v]['strict'],records[i]['policies'][v]['harm']] for v in variants(focus) for i in range(200) if ds[i]['arms'][v]['matched']])
        limits=[min(-1,changes[:,:2].min()-.5),max(1,changes[:,:2].max()+.5)]
        score.plot(limits,limits,color='#96a5aa',ls='--',lw=1.2)
        score.axhline(0,color=NAVY,lw=1);score.axvline(0,color=NAVY,lw=1)
        for mask,color,label in [(changes[:,2]+changes[:,3]==0,'#88939b','Other'),(changes[:,2]>0,TEAL,'Strict'),(changes[:,3]>0,RUST,'Harmful')]:
            score.scatter(*changes[mask,:2].T,s=23,color=color,label=label,edgecolor='none',alpha=.7)
        score.legend(frameon=False,ncol=3,fontsize=9,loc='lower left',bbox_to_anchor=(0,1.01))
        score.set(xlim=limits,ylim=limits,xlabel='Hidden margin before editing',ylabel='Hidden margin after editing')
        score.grid(alpha=.20)
        for k,color in [('oldF',RUST),('native',BLUE),('online',TEAL)]:
            a=[row['policies'][v]['change'] for i,row in enumerate(records[:200]) for v in variants(k) if ds[i]['arms'][v]['matched']]
            ax.scatter([sum(t['entries_changed'] for t in e)/1e6 for e in a],[math.sqrt(sum(t['delta_l2']**2 for t in e)) for e in a],
                       s=27,alpha=.54,edgecolor='none',label=shortlabel(k),color=color)
        ax.legend(frameon=False,ncol=3,fontsize=9,loc='lower left',bbox_to_anchor=(0,1.01));ax.set_xlabel('Million entries changed per edit');ax.set_ylabel('Frobenius norm of change');ax.grid(alpha=.22)
    elif n==24:
        fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
        for seed,color in zip(seeds,[TEAL,BLUE,RUST]):
            st=get('train.done')['checkpoints']['native'+str(seed)]['stats']
            axes[0].plot(range(1,11),[a['loss'] for a in st['history']],color=color,label=str(seed),marker='.')
        axes[0].set_title('Supervised training',loc='left');axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Training loss');axes[0].legend(frameon=False);axes[0].grid(alpha=.2)
        y=np.arange(len(transfer))
        for j,col,title in [(1,TEAL,'Strict'),(2,RUST,'Harmful')]:
            bars=axes[1].barh(y+(j-1.5)*.35,[average(v)[:,j].sum() for v in transfer],.31,label=title,color=col)
            axes[1].bar_label(bars,fmt='%.1f',padding=4)
        axes[1].set_yticks(y,[shortlabel(v) for v in transfer]);axes[1].invert_yaxis()
        axes[1].set_title('CounterFact · test',loc='left')
        axes[1].set_xlabel('Mean count per 100 edits')
        axes[1].margins(x=.25);axes[1].legend(frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(0,1.1))
    elif n==25:
        fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
        kinds=['oldF']+transfer
        data0=[average(k,zs=True) for k in kinds]
        original=[mean(mean(row['before'][k]) for row in records[200:]) for k in range(3)]
        labels=[shortlabel(k) for k in kinds]
        y=np.arange(len(kinds))
        for j,col,label in zip([0,1,2],[TEAL,BLUE,GOLD],['Source','Rephrase','Locality']):
            axes[0].barh(y+(j-1)*.23,[(v[:,j+4].mean()-original[j])*100 for v in data0],.21,color=col,label=label)
        axes[0].set_yticks(y,labels);axes[0].invert_yaxis();axes[0].axvline(0,lw=1,color=NAVY)
        axes[0].legend(frameon=False,ncol=3,fontsize=9,loc='lower left',bbox_to_anchor=(0,1.02));axes[0].set_xlabel('Change from base Qwen · percentage points')
        improved=[]
        for method in kinds:
            per_seed=[]
            for v in variants(method):
                paired=[(r['before'][1],r['policies'][v]['after'][1]) for j,r in enumerate(records[200:]) if ds[200+j]['arms'][v]['matched']]
                per_seed.append(sum(mean(b)>mean(a) for a,b in paired))
            improved.append(mean(per_seed))
        horizontal(axes[1],labels,improved,'Higher rephrase token accuracy · cases / 50',TEAL)
        axes[1].set_xlabel('Strict successes for every tested policy · 0 / 50')
    else:
        fig,axes=plt.subplots(1,2,figsize=(11.8,5.3),layout='constrained')
        rows=comparisons()
        for j,ax in enumerate(axes):
            for idx,row in enumerate(rows):
                v,lo,hi=map(float,re.findall(r'[+-]\d+\.\d+',row[j+1]))
                ax.plot([lo,hi],[idx,idx],color=[TEAL,RUST][j],lw=2.5)
                ax.scatter(v,idx,color=NAVY,s=25,zorder=5)
            ax.set_yticks(np.arange(len(rows)),[r[0] for r in rows] if j==0 else [])
            ax.invert_yaxis();ax.axvline(0,color='#757575',ls='--')
            ax.set_title(['Change in strict successes','Change in harmful edits'][j])
            ax.set_xlabel('Count difference per 100 edits · 95% interval');ax.grid(axis='x',alpha=.22)
    fig.suptitle(captions[n],fontsize=14,fontweight='bold')
    buffer=io.BytesIO()
    fig.savefig(buffer,format='png',dpi=140,bbox_inches='tight',pad_inches=.20)
    plt.close(fig)
    return buffer.getvalue()


def aphase(i):
    if i==20:
        body=summary_table(choices[:6])
        c=comparisons()
        body+='\n\n'+mdtable(['Contrast','Δ strict [95%]','Δ harmful [95%]','Δ lost [95%]'],c[:5])
    if i==21:
        body=summary_table(['basic','native'])
        n=[]
        for label in ['basic','native','noRequest','shuffleRequest','rotate']:
            changed=[ds[j]['arms'][label+str(s)]['layers']!=ds[j]['arms']['native'+str(s)]['layers'] for s in seeds for j in range(200)]
            layers=[ds[j]['arms'][label+str(s)]['layers'][0] for s in seeds for j in range(200)]
            n.append([shortlabel(label),sum(changed),len(set(layers)),layers.count(0),Counter(layers).most_common(1)[0][0]])
        body+='\n\n'+mdtable(['Policy','Layer differs from native / 600','Distinct layers','Layer 0 / 600','Mode'],n)
    if i==22:
        body=mdtable(['Target','Observed','Forecast','AUROC','Mean sq. error','Mean abs. error'],forecast()[0])
    if i==23:
        body=mdtable(['Policy','Proposals','Layer 0','Distinct layers','Up matrix','Two layers','Changed entries (M)','Norm'],counts())
        samples=[]
        for positive in ['strict','harm']:
            for j,row in enumerate(records[:200]):
                a=ds[j]['arms'][champion]
                b=row['policies'][champion]
                if a['matched'] and b[positive]:
                    d=b['change'][0]
                    samples.append([ds[j]['subject'],ds[j]['id'],positive,d['layer'],f"{d['strength']:.4f}",f"{d['entries_changed']:,}",f"{row['before'][1]:+.2f} → {b['after'][1]:+.2f}",b['lost']])
                    break
        body+='\n\nFirst matched example of each observed outcome in test order. Positive margins favor the requested answer.\n\n'+mdtable(['Subject','ID','Event','Layer','Strength','Entries','Hidden margin','Lost'],samples)
    if i==24:
        body='### Matched budgets\n\n'+summary_table(['oldF']+transfer)+'\n\n### Validation cutoffs, with skipping allowed\n\n'+summary_table(['oldF']+transfer,'natural')
        cp=get('train.done')['checkpoints']
        body+='\n\n### Training and selection\n\n'+mdtable(['Controller','Seed','Best epoch','Panel reward','Squared forecast error','Selection score'],[[shortlabel(v),s,'64 steps' if v=='online' else cp[v+str(s)]['stats']['best']+1,*[f"{lock['validation'][v+str(s)][k]:.4f}" for k in ['reward','brier','quality']]] for v in transfer for s in seeds])
    if i==25:
        before_after,pp,lost,gained=transfer_tests()
        body='### zsRE · 50 edits per policy\n\n'+summary_table(['oldF']+transfer,zs=True)
        body+='\n\n### zsRE · validation cutoffs\n\n'+summary_table(['oldF']+transfer,'natural',True)
        body+='\n\n### Direct counts for the validation-selected checkpoint\n\n'+mdtable(['Test','Denominator','Before','After'],before_after)
        body+=f'\n\nMMLU-Pro changed by **{pp:+.2f} percentage points** across the three isolated edits. Qwen lost {lost} previously correct responses and gained {gained}. All three losses came from one question, ID 4882, repeated across edits.'
        m=get('external.done')
        original=np.array(m['gold'])==m['base']
        follow=[]
        for j in lock['general']:
            after=np.array(m['gold'])==m['after'][str(j)]
            follow.append([ds[j]['subject'],ds[j]['id'],int(original.sum()),int(after.sum()),int((original&~after).sum()),int((~original&after).sum())])
        body+='\n\n'+mdtable(['Edited subject','ID','Before / 70','After / 70','Lost','Gained'],follow)
        body+='\n\n'+mdtable(['CounterFact+ · 1,600 prefixed prompts','Original','After matched selection'],[[x,*plus(x)] for x in [champion,'oldF']])
    if i==26:
        body=mdtable(['Editor','Strict','Harmful','Lost','Source','Rephrase','Nearby'],alternative())
    if i==27:
        body=mdtable(['Contrast','Δ strict [95%]','Δ harmful [95%]','Δ lost [95%]'],comparisons())
        body+='\n\n'+mdtable(['Method','Seed','Strict','Harmful','Lost','zsRE strict'],[[shortlabel(k),s,*data(k+str(s))[:,1:4].sum(0).astype(int).tolist(),int(data(k+str(s),zs=True)[:,1].sum()) if k in transfer else '—'] for k in choices for s in seeds])
    return body

def success_rows():
    s,h=average(focus)[:,1:3].sum(0);z=average(focus,zs=True)[:,1].sum()
    pp=transfer_tests()[1]
    return [['CounterFact strict / 100','≥ 40',f'{s:.1f}',s>=40],['Harmful / 100','≤ 10',f'{h:.1f}',h<=10],
            ['zsRE strict / 50','≥ 15',f'{z:.1f}',z>=15],['MMLU-Pro change','≥ −1 pp',f'{pp:+.2f} pp',pp>=-1]]
def target_table():
    return mdtable(['Outcome','Target','Observed','Status'],[[*r[:3],'Met' if r[-1] else 'Missed'] for r in success_rows()])
def notes_for(i):
    c=comparisons()
    if i==20:
        return f"""**Question.** Does the pretrained decision head help when request information and numerical evidence are held fixed?

Qwen3.5-2B-Base supplied unmodified activations and full-answer gradients. The d1-Omni-600M encoder produced a request vector in a separate pass. We adapted the two-block d1 decision head, including a rank-eight residual inside the last feed-forward layer. The native and randomly initialized heads used the same d1 request vectors, inputs, edit executor, training cases and seeds. The numerical control uses a smaller network without the text representation.

We trained on four randomized trials per subject from 400 earlier training subjects and selected checkpoints on 80 validation subjects. We screened out cases where the base checkpoint already passed the source test. We required compatible answer tokenization and distinct first tokens for the new and old targets. The new tests contain 200 CounterFact and 100 zsRE subjects plus 20 separate multi-hop cases. After case and whitespace normalization the 320 names were disjoint from 1,320 historical subjects. Aliases may escape this test. Each controller selected 100 of the 200 CounterFact subjects before measuring any changes. A strict edit must win on the original wording, newly win on a hidden rephrasing and keep all previously correct answers to eight hidden neighbors. A harmful edit loses at least one such answer. Lost counts individual answers.

The randomly initialized head averaged **21 strict successes**, compared with **14** for the pretrained head. The paired difference for pretrained minus random was **{c[0][1]}**. Both averaged 10.3 harmful edits. The random head was trained on the same labels and made deterministic choices at test time. The interval describes uncertainty across subjects for these trained models. Both models retain the pretrained request encoder. The comparison isolates the starting decision head within this design.

Counts are means across the same three seeds. Source, rephrase and neighboring accuracies include skipped cases. Request removal, within-split shuffling and rotation by 11 layer slots are inference interventions on the same supervised checkpoints."""
    if i==21:
        extra=sum(ds[j]['arms']['native'+str(s)]['layers'][0]==0 for s in seeds for j in range(200))
        return f"""We added 16 features to the 36 original measurements. Four contrast activation and gradient sensitivity with the subject’s layer average, four compare adjacent layers and eight measure overlap between activation and reference groups. The smaller feature set uses the same input projection with the added columns zeroed.

Across all three seeds, removing the text representation changed only 5 of 600 layer choices. The expanded model chose layer 0 on **{extra} of 600** first choices. For context, in the randomized training records layer 0 caused harm in 11 of 66 trials and layer 23 in 65 of 67 trials. The reward penalized those losses. Position may also have encouraged a shortcut. These measurements do not identify a unique cause. The heatmap shows percentages per row across fresh subjects and seeds. Cells below half a percent are unlabeled."""
    if i==22:
        z=forecast()[0]
        return f"""The controller predicts five outcomes before editing. One temperature per checkpoint selected on validation cases rescales the logits. These predictions share the d1 representation with the layer ranker. Severity is the number of previously correct answers lost divided by eight.

We evaluated all 200 first-choice proposals of **{champion}**, including cases it would skip. The strict-success AUROC was **{z[4][3]}** and the damage AUROC was **{z[2][3]}**. A value of 0.5 is chance ranking. The score ranked hidden-wording wins more reliably than strict success. It overpredicted the frequency of harm and underpredicted strict successes. The forecast targets were learned from randomized training actions. The generated action can differ from those trials."""
    if i==23:
        online=counts()[-1]
        return f"""The online policy could choose an up- or down-projection, one or two layers, a continuous strength and an input-retention fraction. The executor takes outer products of activation and gradient directions. It scales a two-layer proposal to the norm budget of the first layer. Each real BF16 edit was restored and checked bit for bit.

Exploration tried the up-projection in {sum(q['decision']['up'] for q in updates)} of 192 training actions and two layers in {sum(len(q['decision']['layers'])>1 for q in updates)}. At deterministic test time those choices occurred on **{online[4]} and {online[5]} of 600** proposals. The initial biases favored one down-projection. The short training schedule leaves their influence unresolved.

The right panel shows all 300 matched supervised edits across three seeds. Dots above the diagonal moved toward the requested answer. A positive hidden margin still needs a source win and preserved neighbors to count as strict.

The five count columns cover all proposals. The last two columns summarize actual matched edits. Previous F is one frozen checkpoint. The other rows pool three runs on the same subjects."""
    if i==24:
        return f"""We compared supervised training, offline reward-weighted updates, a stronger penalty on neighboring losses and online feedback. The offline approaches initialized from the same supervised model within each seed. Their four additional epochs used the logged outcomes. The online policy sampled one action on each of 64 training subjects per seed, observed the complete answer and neighborhood scores and updated after every action.

The offline bandit reduced harmful edits from 10.3 to 6.3 per 100 edits. The paired change was −4.0 [−8.3, −0.7]. Its change in strict successes was +1.0 [−4.0, +6.0]. Evidence for reduced harm is stronger than evidence for increased success.

The online arm also changes the available edit operations and sparsity, so differences include more than the training objective. The selection rule maximized the average validation reward of the preferred logged layer minus mean squared forecast error. **{shortlabel(focus)}** won among the four direct policies. We used the first predetermined seed, {seeds[0]}, for focused tests. A logged layer’s randomized parameters can differ from the generated ones.

The random-head control is outside this four-way choice. Free thresholds used each checkpoint’s median validation score. A lower count of harmful edits at low coverage can result from skipping difficult subjects."""
    if i==25:
        return f"""zsRE reserves a hidden rephrase and a locality question. A strict success requires exact teacher-forced target tokens on both wordings, a newly correct rephrasing and preservation of all previously correct locality tokens. The last three percentages include skips. We reused the source question when there was no practice paraphrase.

Every policy skipped all 100 zsRE questions under its validation cutoff. At 50 forced edits per policy, **no target’s first token became the top prediction on either wording**. Later tokens sometimes improved when the correct preceding tokens were supplied. This explains the positive token averages alongside zero strict successes. In the separate 24-case CounterFact generation sample, the requested answer never appeared as the first words on either wording, before or after editing.

We tested the first 24 selected CounterFact subjects in test order. We also ran **{champion}** on 20 single-edit MQuAKE-CF-3k-v2 cases. Direct target matches rose from 0 to 4 of 20, with zero accepted multi-hop completions across 60 prompts. For MQuAKE we tested the direct target and three published multi-hop questions per case. A match requires the generated text to begin with a target or accepted alias, ignoring case and leading whitespace, at a word boundary. Generation used up to eight direct tokens and ten multi-hop tokens.

On the 3,270 labeled BoolQ development items, adapting d1’s text head changed 11 answers. Five became correct and six became wrong, for a net loss of one. The Qwen capability check uses zero-shot answer-letter scoring on 70 previously unused MMLU-Pro questions, five per category, repeated after three isolated edits. These are local evaluations on published datasets. The small transfer panels cannot establish broad competence."""
    if i==26:
        return """All editors received the same 24 randomly selected CounterFact subjects. We forced one action for each subject, including those a controller would normally skip. Each comparison starts from the original weights. The published approaches differ in their fitting cost and training needs.

Direct SGD updates layer 18 in six steps. Rank-four LoRA trains two factors for six steps. The other four comparisons are **local adaptations**. The fitted rank-one editor uses a regularized key and an optimized value. The distributed editor shares that value across layers 14, 16 and 18 and refreshes the keys. The null-space editor projects away the two visible reference keys. The learned map transforms gradient factors with a small residual network trained on 48 earlier subjects.

The distributed editor had the most strict successes, 8 of 24, and 13 harmful edits. The selected d1 checkpoint had 4 strict successes and 4 harmful edits. Direct SGD, LoRA and the learned gradient map each won on both target wordings for all 24 subjects and damaged neighbors on every subject. This illustrates why the strict test includes preservation. We did not optimize the baselines on test cases. Their learning rates, layer choices and update norms could strongly affect this comparison.

These adaptations examine principles from [ROME](https://arxiv.org/abs/2202.05262), [MEMIT](https://arxiv.org/abs/2210.07229), [AlphaEdit](https://arxiv.org/abs/2410.02355) and [MEND](https://arxiv.org/abs/2110.11309). We used local reference statistics and training on this Qwen checkpoint. The numbers cannot be attributed to the authors’ full implementations."""
    if i==27:
        references=[r for r in records[:200] if 'reference' in r]
        flips=sum((a>0)!=(b>0) for r in references for a,b in zip(r['before'],r['reference']))
        diff=max(abs(a-b) for r in references for a,b in zip(r['before'],r['reference']))
        return f"""The 95% paired bootstrap resamples 200 subjects together across policies 5,000 times and holds the decisions fixed. We average within subject across the three trained seeds first. Intervals reflect subject variation, with no multiplicity correction. Seed rows expose training variation separately. Skipped subjects contribute zero edit events. A resample can contain a different number of selected cases.

A fresh Qwen load reproduced **{replay()} of 30** saved measurements exactly, including change statistics. As a separate implementation check, the optimized scoring batch differed from the earlier batching by at most {diff:.4f} log-probability units over five original CounterFact cases, with {flips} preference changes across 50 margins. Each primary comparison used identical batching before and after its edit. Repeated measurements do not expand the test set.

{target_table()}

The three edit targets use the mean across the selected training method’s seeds. The capability target uses the first seed only. The control comparisons and the small MMLU-Pro sample limit the conclusions."""


def lead():
    return 'Yes, within a constrained editor. On fresh CounterFact subjects, a trained control with a randomly initialized decision head achieved more strict successes than pretrained d1. Learning from past edits reduced damage to nearby facts, but exact corrections still failed on zsRE.'
def headline():
    return """**The pretrained decision head gave no advantage in this experiment.** On 200 fresh CounterFact subjects, each controller could edit 100. Across three training seeds the supervised d1 controller averaged **14 strict successes**. A control trained with the same evidence and a randomly initialized head averaged **21**. Both retained the same pretrained request encoder.

**Learning from past edits reduced collateral damage.** Offline reward training reduced harmful edits from 10.3 to 6.3 per 100. The change from 14 to 15 strict successes remains uncertain. The supervised method won the validation comparison among the four direct policies and missed all four study targets on the held-out data. We kept that selection fixed.

An edit counts as strict when Qwen prefers the requested answer on both wordings, newly prefers it on the hidden wording and retains every previously correct neighboring answer. This preference test is easier than generating the answer freely. Strict successes on zsRE were zero for every tested policy."""
def conclusion():
    return """**What worked.** A trained controller can choose a layer and the size of a reversible weight change. The strongest positive result is fewer damaged neighboring facts after offline reward training. This gain deserves replication on a separate test panel.

**What remains unresolved.** The executor still constructs the update from Qwen’s activations and gradients. Removing the request vector changed only 5 of 600 layer choices. A trained random-initialization control outperformed the pretrained head on strict success. These results give little evidence that pretrained d1 understood which weight edits the text required. They also give no evidence of a general improvement in Qwen.

**Next test.** Collect different edits for the same training subject at several layers and strengths. Include cases where every edit fails and allow abstention. Train on how the outcome changes with the actual proposed action. Compare against the same trained controls and a fixed layer-0 rule on fresh subjects. Score the first generated token, the complete answer and neighboring facts before increasing model size."""


def traces():
    multi=get('multi.gz')
    for i,d in enumerate(ds):
        bench='CounterFact' if i<200 else 'zsRE' if i<300 else 'MQuAKE'
        title=f"{i} · {d['id']} · {d['subject']} · {d['old']} → {d['new']}"
        record=records[i] if i<300 else multi[i-300]
        ref=f"runs/milestone2/outcome_{i//5*5}.gz" if i<300 else "runs/milestone2/multi.gz"
        parts=[f'<p><a href="{ref}">Raw outcome</a> · <a href="runs/milestone2/decisions.gz">Frozen layer scores, control values and forecasts</a></p>']
        def display_table(rows):
            cells=[]
            for k,line in enumerate(rows):
                tag='th' if not k else 'td'
                cells.append('<tr>'+''.join(f'<{tag}>{html.escape(str(t))}</{tag}>' for t in line)+'</tr>')
            return '<table>'+''.join(cells)+'</table>'
        table=[['Policy','Layer','Rank','Chosen','Free','Strength','Entries','Hidden before → after','Lost']]
        if i<300:
            if i<200:
                a=d['arms'][champion]
                parts.append('<p>'+html.escape(champion)+' · Predicted before editing</p>')
                parts.append(display_table([['Source win','Hidden win','Any harm','Fraction lost','Strict success'],[as_pct(x) for x in a['forecast']]]))
            for v,o in record['policies'].items():
                a=d['arms'][v]
                f=o['change']
                y=record['before'];z=o['after']
                if i<200:shift=f"{y[1]:+.2f} → {z[1]:+.2f}";lost=o['lost']
                else:shift=f"{mean(y[1]):.2f} → {mean(z[1]):.2f}";lost=zscore(y,z)[2]
                table.append([v,','.join(x['matrix']+' '+str(x['layer']) for x in f),a['rank'],'yes' if a['matched'] else '–','yes' if a['natural'] else '–',
                    ', '.join(f"{x['strength']:.3f}" for x in f),f"{sum(x['entries_changed'] for x in f):,}",shift,lost])
            parts.append(display_table(table))
            if i in lock['comparison']:
                file=f'runs/milestone2/baseline_{i}.gz'
                parts.append(f'<p><a href="{file}">Forced baseline edits and training losses</a></p>')
                items=[['Editor','Layers','Norm','Hidden margin','Strict','Lost']]
                for tag,q in get(f'baseline_{i}.gz')['edits'].items():
                    changes=q['change']
                    items.append([tag,', '.join(str(d['layer']) for d in changes),f"{math.sqrt(sum(d['delta_l2']**2 for d in changes)):.3f}",f"{q['after'][1]:+.3f}",int(q['strict']),q['lost']])
                parts.append(display_table(items))
            if 'greedy' in record:
                parts.append(display_table([['Generated','Before','After'],*[ [t,b,a] for t,b,a in zip(['Source','Hidden'],record['greedy'],record['policies'][champion]['greedy'])]]))
        else:
            parts.append(display_table([['Layer','Matrix','Strength','Changed entries','Direct before','Direct after'],*[[x['layer'],x['matrix'],round(x['strength'],4),x['entries_changed'],record['before']['single'][0],record['after']['single'][0]] for x in record['delta']]]))
            parts.append(display_table([['Question','Before','After'],*zip(record['questions'],record['before']['text'],record['after']['text'])]))
            parts.append('<p>Accepted answers · '+html.escape(', '.join(record['gold']))+'</p>')
        yield bench,title,''.join(parts)

def trace_html():
    return ''.join('<details><summary>'+html.escape(bench+' · '+title)+'</summary>'+detail+'</details>' for bench,title,detail in traces())
def resource_note():
    perf=resource_table()
    duration=sum(float(t[2]) for t in perf)
    breaks=sum(t[4] for t in perf)
    return f"""### Resources and reproducibility

The GPU guard enforced a 5 GiB memory cgroup with worker swap disabled and suspended the worker at 79°C until it cooled to 69°C. The monitor recorded a sampled peak of {max(x[3] for x in perf):.2f}°C and at least {breaks} cooling pauses across approximately {duration:.1f} minutes of logged stages. The guard checked system RAM and GPU headroom before each stage. The memory peak includes reclaimable file cache and is cumulative within a shared scope. Monitoring uses samples. The peak can exceed the pause threshold between samples.

{mdtable(['Stage','Exit','Minutes','Peak °C','Pauses','Scope GiB','OOM kills'],perf)}

After 185 completed cases we paused the evaluation to investigate disk activity. A temperature query timed out during this pause, so the guard stopped that worker. No completion record was available for that segment. The partial row above ends at its last periodic sample. Scoring resumed from case 186. Subsequent runs used in-process NVML monitoring, integer temperature samples, no CUDA disk cache and a 12 MiB sampled worker write limit per stage.

The original decision-lock and evaluation scope had accumulated 4,513,792 bytes of disk writes when checked at the pause. For the remaining stages, the final sampled cgroup write deltas total {sum(r.get('scope_writes',0) for r in monitor)/2**20:.2f} MiB. Worker counters for those same stages total {sum(r.get('worker_writes',0) for r in monitor)/2**20:.2f} MiB. The two measures overlap. These counters cover particular processes and time periods. They exclude publishing the notebook and report. System-wide disk totals include other activity.

For the stages with write sampling, the entire SSD recorded {sum(r.get('device_writes',0) for r in monitor)/2**20:.1f} MiB of writes across all processes. The totals cannot explain earlier system activity. The largest reported PyTorch allocation was {max(get(r['end']+'.done').get('peak',0) for r in monitor if not r['code']):,} MiB on an RTX 3050 laptop GPU. The run recorded no out-of-memory kills in completed stages.

The new training and evaluation files live under [runs/milestone2](runs/milestone2/). Each model adaptation is stored separately under ~/Models/DWSP-d1-omni-600M-scorer/milestone2. No base checkpoint is overwritten.

[Protocol](runs/milestone2/protocol.json) · [Validation and decision lock](runs/milestone2/freeze2.done) · [All decisions](runs/milestone2/decisions.gz) · [Online rewards](runs/milestone2/online.gz) · [Hardware log](runs/milestone2/monitor.jsonl) · [Reload checks](runs/milestone2/confirm.done)

[Collection](milestone2.py) · [Guard](milestone2_guard.py) · [Training](milestone2_policy.py) · [Evaluation and baselines](milestone2_eval.py) · [Analysis](milestone2_results.py)

Data sources include [CounterFact and zsRE](https://rome.baulab.info/data/dsets/), [BoolQ](https://github.com/google-research-datasets/boolean-questions), [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) and [MQuAKE v2](https://github.com/princeton-nlp/MQuAKE). The measurements here are local experiments with custom splits and evaluation rules."""
def digest_inputs():
    files=[p for p in P.rglob('*') if p.is_file()]
    files+=list(ROOT.glob('milestone2*.py'))+[ROOT/'data/mquake_v2.json.gz']
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}
def narratives():
    d={n:notes_for(n) for n in titles}
    return d

def outputs(n):
    if n=='traces':
        return [('text/html',trace_html())]
    if n=='resources':
        return [('text/markdown',resource_note())]
    return [('text/markdown',aphase(n)),('image/png',base64.b64encode(plot(n)).decode('ascii'))]
def present(n):
    from IPython.display import display
    setup()
    for mime,val in outputs(n):display({mime:val},raw=True)

def make_cells():
    from nbformat.v4 import new_markdown_cell,new_code_cell,new_output
    summary=validation()
    text=narratives()
    def md(s):return new_markdown_cell(s,metadata={'dwsp_m2_kind':'narrative'})
    def result(k,count):
        # Identical function supplies stored outputs and the public read-only display helper.
        output=[new_output('display_data',data={mime:val},metadata={}) for mime,val in outputs(k)]
        return new_code_cell('from milestone2_results import present\npresent('+repr(k)+')',outputs=output,execution_count=count,metadata={'dwsp_m2_kind':str(k)})
    toc=' · '.join(f'[{n}](#phase-{n})' for n in titles)
    cells=[md('<a id="m2-index"></a>\n# Milestone 2 results · Reliability and transfer\n\n'+headline()+'\n\n'+
         target_table()+'\n\n'+summary+'\n\n**Phases** &nbsp; '+toc+' · [Decision records](#m2-traces) · [Run log](#m2-resources)')]
    for n in titles:
        cells.append(md(f'<a id="phase-{n}"></a>\n## Phase {n} · {titles[n]}\n\n'+text[n]+'\n\n[Milestone 2 index](#m2-index)'))
        cells.append(result(n,n-19))
    cells.extend([md("""<a id="m2-traces"></a>
## Decision records

Each entry lists the edits that were actually evaluated. Chosen denotes the matched budget. Free denotes the validation cutoff. Hidden scores are preference margins for CounterFact and token accuracy for zsRE. An unselected row can have a measured outcome for analysis. The frozen decisions file includes skipped proposals, all layer scores and the predicted risks. Each CounterFact trace also shows the first supervised checkpoint’s forecasts before editing. The multi-hop rows show generated answers."""),result('traces',9),md('<a id="m2-resources"></a>\n## Evidence and execution'),result('resources',10)])
    code=''.join('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>' for p in sorted(ROOT.glob('milestone2*.py')))
    cells.append(new_code_cell("from pathlib import Path\nimport html\nfrom IPython.display import HTML, display\nfor p in sorted(Path('.').glob('milestone2*.py')):\n    display(HTML('<details><summary>'+p.name+'</summary><pre>'+html.escape(p.read_text())+'</pre></details>'))",
        outputs=[new_output('display_data',data={'text/html':code})],execution_count=11,metadata={'dwsp_m2_kind':'programs','dwsp_inputs':digest_inputs()}))
    cells.append(md('## Milestone 2 conclusion\n\n'+conclusion()+'\n\n[Milestone 2 index](#m2-index) · [Project contents](#contents)'))
    return cells
def verify_section(book):
    text=validation()
    cells=[c for c in book['cells'] if c['metadata'].get('dwsp_milestone')==2]
    versions=[c for c in cells if 'dwsp_inputs' in c['metadata']]
    check(versions,'No evidence manifest')
    for name,expected in versions[0]['metadata']['dwsp_inputs'].items():
        check(sha(ROOT/name)==expected,'Evidence changed '+name)
    for c in cells:
        k=c['metadata'].get('dwsp_m2_kind','')
        if k.isdigit():
            check(''.join(c['outputs'][0]['data']['text/markdown'])==aphase(int(k)),'Analysis changed '+k)
    return text
if __name__=='__main__':
    import master_notebook as mn
    if sys.argv[1:]==['--append']:
        require_hash='6680863b5d68e8cb536a86cc91e1b92e0f263061b78e8395539ac32665dfddfe'
        check(sha(mn.MASTER)==require_hash,'Master changed since preflight')
        cells=make_cells()
        candidate=mn.extended(mn.read(mn.MASTER),2,'milestone-02','Reliability and transfer',cells)
        verify_section(candidate)
        mn.append_section(2,'milestone-02','Reliability and transfer',cells)
        print(verify_section(mn.read(mn.MASTER)))
    elif sys.argv[1:]==['--check']:
        print(verify_section(mn.read(mn.MASTER)))
    else:print(validation())

