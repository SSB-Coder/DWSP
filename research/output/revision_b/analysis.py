"""Regenerate Strategy B tables from the read-only evidence. Run from the DWSP project root."""
import sys,os,math,json,csv,hashlib,statistics,collections
from pathlib import Path
root=Path.cwd()
sys.path.insert(0,str(root))
from revision_b_blocks import *
from revision_b_audit import dataset,classify,curve
from revision_b_queue import order
from milestone9_calibration import transform
import numpy as np
D=Path(__file__).resolve().parent
T=D/'tables'
A=D/'source'
for z in [T,A]:z.mkdir(exist_ok=True)
def write(path,s):
 if not path.exists() or path.read_bytes()!=s.encode():path.write_text(s)
def tab(name,rows):
 import io
 s=io.StringIO()
 w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
 w.writeheader()
 for r in rows:w.writerow({k:round(float(v),7) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
 write(T/(name+'.csv'),s.getvalue())
def files(stage):
 rec=require(stage)
 return list(collect({n:h for n,h in rec['files'].items() if '_lock.gz' not in n}))
p=verify(True)
assert require('verified')['lock']==LOCK
for stage in ['audit']+order:require(stage)
S=p['seeds']
R=readb('results.json')
audit=readb('audit.gz')
d=dataset()
rel=[d[i]['requested_rewrite']['relation_id'] for i in p['cf']]
assert len(set(rel))==33
assert len(set(p['cf']))==800
assert classify(' LONDON.',['London'])['normalized'] and classify(' London, UK',['London'])['prefix']
assert not classify('Londonderry',['London'])['prefix'] and classify('Sega '*12,['Sega'])['degenerate']
def event(a,b):
 # Independent reconstruction from the raw unrounded score margin signs.
 before=np.asarray(a)>0
 after=np.asarray(b)>0
 assert np.isfinite([a,b]).all()
 lost=sum(before[2:10]&~after[2:10])
 return [int(after[0] and after[1] and not before[1] and lost==0),int(lost>0),lost,sum(before[2:10]),sum(after[10:18]),sum(before[10:18]),int(after[0]),int(not before[1] and after[1])]
def stats(y):
 n=len(y)
 s,h,l,r,plus,plus0,src,para=y.sum(0)
 return dict(n=n,strict=s,harm=h,lost=l,at_risk=r,success_pct=100*s/n,harm_pct=100*h/n,lost_at_risk_pct=100*l/r,primed_pre_pct=100*plus0/(8*n),primed_post_pct=100*plus/(8*n),source_pct=100*src/n,para_flip_pct=100*para/n)
def mean(x):return float(np.mean(x))
def tags(a):
 return [a+str(seed) for seed in S] if a in ['F','G','P','H','I','JR'] else [a]
arms=['F','G','P','H','I','J1','J2','J18','J19','J20','JR']
Y={};rank={};acts={};base=[];W={};byseed=[];diagnostics=[];calibration=[];lines=[];budgets=[];roc=[];channels={}
for group in ['main','controls']:
 v=readb('validation_'+group+'_lock.gz')
 rank.update({t:np.array(rr) for t,rr in v['ranks'].items()})
 for f,h in v['dependencies'].items():
  assert sha256(B/(f+'.gz'))==h
  for k,a in readb(f+'.gz')['actions'].items():acts[k+f.split('_')[1]]=a[:800]
 rows=files(group+'_0')+files(group+'_400')
 assert [r['id'] for r in rows]==p['cf']
 if group=='main':base=[r['before'] for r in rows]
 assert base==[r['before'] for r in rows]
 for tag in v['ranks']:
  y=Y[tag]=np.array([event(r['before'],r['events'][tag]['after']) for r in rows])
  w=W[tag]=np.array([[q['layer'],q['delta_l2'],q['relative_l2'],q['entries_changed'],q['inputs']] for r in rows for q in r['events'][tag]['change']])
  assert w.shape==(800,5)
  if tag in acts:
   assert [a['layers'][0] for a in acts[tag]]==w[:,0].tolist()
   support=np.zeros((800,32))
   for i,a in enumerate(acts[tag]):
    k=max(4,min(16,round(a['fine']*16)))
    g=np.array(a['groups']);ix=g.argsort()
    assert g[ix[-k]]>g[ix[-k-1]]
    support[i,ix[-k:]]=1
   channels[tag]=support
   for j,lab,pos in [(4,'success',0),(2,'harm',1)]:
    raw=np.array([a['forecast'][j] for a in acts[tag]])
    for what,pr in [('raw',raw),('adjusted',transform(raw,v['params'][tag][str(j)]))]:
     c=curve(y[:,pos],pr)
     diagnostics.append(dict(tag=tag,target=lab,kind=what,auc=c['auc'],ap=c['ap'],brier=c['brier'],**dict(zip(['TN','FP','FN','TP'],c['tn_fp_fn_tp']))))
     for m,(n,x,z) in enumerate(c['bins']):calibration.append(dict(tag=tag,target=lab,kind=what,bin=m,n=n,predicted=x,observed=z))
  for mode,z in [('forced',y),('selected',y[rank[tag]<=400])]:
   assert z[:,:3].sum(0).tolist()==R['arms'][tag][mode]
   byseed.append(dict(tag=tag,mode=mode,**stats(z)))
  order0=np.argsort(rank[tag])
  c=np.vstack([np.zeros((1,3),int),y[order0,:3].cumsum(0)])
  for b in range(101):
   j=np.searchsorted(c[:,1],b,side='right')-1
   budgets.append(dict(tag=tag,budget=b,edits=j,strict=c[j,0],harm=c[j,1],lost=c[j,2]))
  for j in range(0,801,8):lines.append(dict(tag=tag,edits=j,strict=c[j,0],harm=c[j,1],lost=c[j,2]))
 del rows
summary=[];weights=[]
for arm in arms:
 ts=tags(arm)
 for mode in ['forced','selected']:
  y=np.vstack([Y[t] if mode=='forced' else Y[t][rank[t]<=400] for t in ts])
  summary.append(dict(arm=arm,mode=mode,**stats(y)))
 w=np.vstack([W[t] for t in ts])
 y=np.vstack([Y[t] for t in ts])
 for layer in [-1]+list(range(24)):
  ix=(w[:,0]==layer) if layer>=0 else np.ones(len(w),bool)
  if ix.any():weights.append(dict(arm=arm,layer=layer,n=ix.sum(),success=mean(y[ix,0]),harm=mean(y[ix,1]),norm=mean(w[ix,1]),relative=mean(w[ix,2]),changed=mean(w[ix,3]),active_inputs=mean(w[ix,4])))
tab('by_seed',byseed);tab('controllers',summary);tab('weights',weights);tab('calibration',calibration);tab('diagnostics',diagnostics);tab('budget',budgets);tab('coverage',lines)
tab('uniform_400',[dict(tag=t,**dict(zip(['expected_strict','expected_harm','expected_lost'],a['K_expected']))) for t,a in R['arms'].items()])
# Seed-specific, fixed-panel paired subject intervals are descriptive only.
rng=np.random.default_rng(49018)
contrasts=[]
for seed in S:
 f=Y['F'+str(seed)][:,0];g=Y['G'+str(seed)][:,0]
 diff=f-g
 cnt=np.bincount(diff+1,minlength=3)
 draws=rng.multinomial(800,cnt/800,size=20000)
 lo,hi=np.quantile((draws[:,2]-draws[:,0])/8,[.025,.975])
 contrasts.append(dict(seed=seed,F=f.sum(),G=g.sum(),F_only=cnt[2],G_only=cnt[0],points=diff.sum()/8,low=lo,high=hi))
assert [x['points'] for x in contrasts]==R['primary']['seeds']
tab('contrasts',contrasts)
# Historical data: do not mix these seeds with the primary endpoint.
old=readb('../milestone9/replay9.done')['checks']
assert len(old)==240 and all(q['before'] and q['after'] and q['change'] for q in old)
oldstab=[];oldwt=[];oldbudget=[];oldcover=[];oldcal=[];oldroc=[]
for tag,a in audit['groups'].items():
 oldstab.append(dict(tag=tag,**{k+'_'+name:v for k in ['uniform_per100','selected_per100','eligible_forced_per100'] for name,v in zip(['strict','harm','lost'],a[k])},eligible_selected_n=a['eligible_selected_n']))
 for target in ['strict','harm']:
  u=a[target]
  oldcal.append(dict(tag=tag,target=target,auc=u['auc'],ap=u['ap'],brier=u['brier'],**dict(zip(['TN','FP','FN','TP'],u['tn_fp_fn_tp']))))
  for th,fp,tp,pr in u['rocpr']:oldroc.append(dict(tag=tag,target=target,threshold=th,fpr=fp,tpr=tp,precision=pr))
 for i,vals in enumerate(a['harm_budget']):oldbudget.append(dict(tag=tag,budget=i,edits=vals[0],strict=vals[1],harm=vals[2],lost=vals[3]))
 for i,vals in enumerate(a['prefix']):oldcover.append(dict(tag=tag,edits=i+1,strict=vals[1],harm=vals[2],lost=vals[3]))
 for ii,(layer,norm,changed,inputs,st,ha,lo) in enumerate(a['weights']):oldwt.append(dict(tag=tag,index=ii,layer=int(layer),norm=norm,changed=int(changed),inputs=int(inputs),strict=int(st),harm=int(ha),lost=int(lo)))
for name,rows0 in zip(['historical','historical_diagnostics','historical_ROC_PR','historical_budget','historical_coverage','historical_weights'],[oldstab,oldcal,oldroc,oldbudget,oldcover,oldwt]):tab(name,rows0)
tab('exchange',[dict(selector=k[0],executor=k[1],seed=s,strict=x,harm=y,lost=z) for k,v in audit['exchange'].items() for s,(x,y,z) in zip(p['old'],v)])
write(T/'audit.json',json.dumps({k:v for k,v in audit.items() if k!='groups'},indent=2))
# Direct comparison of seed 2101 to the earlier run.
rep=[]
for k in 'FG':
 tag=k+'2101'
 originals=readb('../milestone9/decisions_2101.gz')['actions'][tag][:800]
 prior=[r for i in range(0,800,5) for r in readb('../milestone9/cf_'+str(i)+'.gz')]
 assert [r['id'] for r in prior]==p['cf']
 for i,(a,b) in enumerate(zip(originals,acts[tag])):
  prev=prior[i];w=prev['events'][tag]
  rep.append(dict(tag=tag,index=i,layer=int(a['layers']==b['layers']),controls=int(a['params']==b['params']),groups=int(a['groups']==b['groups']),density=int(a['fine']==b['fine']),strict_old=event(prev['before'],w['after'])[0],strict_new=Y[tag][i,0],harm_old=event(prev['before'],w['after'])[1],harm_new=Y[tag][i,1]))
tab('retrain',rep)
# Generation. Exact complete matches and prefixes have different denominators.
ali=readb('aliases.gz')
def labels(t):return [t['str'].strip()]+ali.get(t['id'],[])
def inspect(txt,q):
 return [classify(t,labels(q['target_new' if j<2 else 'target_true'])) for j,t in enumerate(txt)]
genrows=[];examples=[];toks=[]
for start in (0,100,200):
 for r in files('generation_'+str(start)):
  i=r['index'];rq=d[r['id']]['requested_rewrite']
  for tag,v in [('base',r['before']),*r['events'].items()]:
   tt=v['text'];hits=inspect(tt,rq)
   oo=[classify(t,labels(rq['target_true'])) for t in tt[:2]]
   b=np.array([h['normalized'] and not h['degenerate'] for h in hits])
   u=np.array([h['prefix'] and not h['degenerate'] for h in hits])
   z=np.array([h['prefix'] for h in hits])
   if tag=='base':init=b;ini=u
   lost=sum(init[2:]&~b[2:])
   yes=int(b[:2].all() and not init[:2].all() and not lost)
   strict=int(Y[tag][i,0]) if tag!='base' else 0
   rec=dict(tag=tag,index=i,case_id=r['id'],selected=int(tag!='base' and rank[tag][i]<=400),strict=strict,behavior=yes,joint=yes*strict,lost=lost,degenerate=sum(h['degenerate'] for h in hits),target_repeat=sum(h['degenerate'] for h in hits[:2]),literal=sum(h['exact'] for h in hits[:2]),normalized=sum(h['normalized'] for h in hits[:2]),source=int(z[0]),paraphrase=int(z[1]),both=int(z[:2].all()),clean_both=int(u[:2].all()),neighbor=sum(b[2:]),neighbor_prefix=sum(u[2:]),prefix_at_risk=sum(ini[2:]),prefix_lost=sum(ini[2:]&~u[2:]),original=sum(h['prefix'] for h in oo),neither=sum(not h['prefix'] and not o['prefix'] for h,o in zip(hits[:2],oo)),prefix_both_strict=int(strict and z[:2].all()))
   # Mutually exclusive pair-level description. Repetition takes priority.
   rec['category']='repeat' if rec['target_repeat'] else 'both' if rec['both'] else 'one' if z[:2].any() else 'old' if rec['original'] else 'neither'
   genrows.append(rec)
   for ix,(a,m) in enumerate([('source',slice(0,1)),('paraphrase',slice(1,2)),('neighbor',slice(2,10))]):
    for ra,prob,lp in v['token_stats'][m]:
     assert isinstance(ra,int) and ra>=1 and 0<=prob<=1 and lp<=0
     toks.append((tag,a,prob,ra,lp))
   if rec['both'] and tag!='base' and len(examples)<2:examples.append((tag,r['id'],rq['target_new']['str'],tt[:2]))
tab('generation',genrows)
counts=[];tokens=[]
for k in ['base','F','G']+list(R['generation_counts_strict_behavior_joint_lost_degenerate'])[1:]:
 sub=[r for r in genrows if r['tag'].startswith(k)]
 for sel in ['all','selected'] if k!='base' else ['all']:
  items=[r for r in sub if sel=='all' or r['selected']]
  c=dict(tag=k,mode=sel,n=len(items),**{key:sum(r[key] for r in items) for key in list(items[0])[4:-1]})
  if sel=='all' and k in R['generation_counts_strict_behavior_joint_lost_degenerate']:
   assert [c[name] for name in ['strict','behavior','joint','lost','degenerate']]==R['generation_counts_strict_behavior_joint_lost_degenerate'][k]
  counts.append(c)
 for a in ['source','paraphrase','neighbor']:
  aa=np.array([r[2:] for r in toks if r[0].startswith(k) and r[1]==a])
  tokens.append(dict(tag=k,prompt=a,n=len(aa),mean_first_probability=mean(aa[:,0]),median_first_rank=np.median(aa[:,1]),mean_per_token_logp=mean(aa[:,2])))
tab('text_summary',counts);tab('token_scores',tokens)
mq=[]
for k in ['raw','qa']:
 q=[r['results'][k] for r in files('generation_mq')]
 for answer in ['old','new']:
  hits=[h for r in q for h in r[answer]]
  mq.append(dict(format=k,target=answer,n=len(hits),**{m:sum(h[m] for h in hits) for m in hits[0]}))
tab('mquake',mq)
# Timing for conventional editors includes common score calls where recorded.
edit=[];val=[];samples=files('conventional_test');tune=require('conventional_tune')['meta']
for k,x in R['conventional'].items():
 for j,(utility,st,nh) in enumerate(tune['validation'][k]):val.append(dict(method=k,setting=j,chosen=int(j==x['setting']),utility=utility,strict=st,harm=-nh))
 e=[];times=[];l2=[];changed=[];apply=[];fits=[]
 for r in samples:
  for name in tags(k):
   a=r['events'][name+'_'+str(x['setting'])]
   e.append(event(r['before'],a['after']))
   l2.append(math.sqrt(sum(m['delta_l2']**2 for m in a['change'])))
   changed.append(sum(m['entries_changed'] for m in a['change']))
   times.append(a['fit_apply_score_s'])
   if 'apply_s' in a:apply.append(a['apply_s'])
   if 'fit_s' in a:fits.append(a['fit_s'])
 assert np.allclose(np.mean(e,axis=0)[:3]*100,x['rates_per100'])
 edit.append(dict(method=k,setting=x['setting'],**stats(np.asarray(e)),noop=changed.count(0),mean_norm=mean(l2),mean_entries=mean(changed),median_timed_s=np.median(times),median_apply_s=np.median(apply) if apply else '',median_fit_s=np.median(fits) if fits else ''))
tab('editors',edit);tab('tuning',val)
log=[json.loads(r) for r in (B/'monitor.jsonl').read_text().splitlines()]
ends=[a for a in log if 'end' in a]
assert [a['end'] for a in ends if a['exit']==0]==order
starts=[l for l in log if 'start' in l]
assert len(starts)==len(ends)
resource_rows=[]
for start,a in zip(starts,ends):
 assert start['start']==a['end'] and start['cap']==5*2**30 and start['swapcap']==0
 resource_rows.append(dict(stage=order.index(a['end'])+1,**a,started=start['time'],resume_C=start.get('resume_c',69),allocation_MiB=require(a['end'])['meta']['peak'] if a['exit']==0 else ''))
tab('resources',resource_rows)
print('Run',len(ends),[sum(a[j] for a in ends) for j in ['seconds','writes','rests','cool','pace']],max(a['ram'] for a in ends),max(a['peak'] for a in ends),max(a['allocation_MiB'] or 0 for a in resource_rows))
print('Examples',examples)
print('primed',sum(np.asarray(base)[:,0]>0),sum(np.asarray(base)[:,1]<=0))

# Exploratory lexical check of the MQuAKE floor. Even embedded mentions are not judgments.
import re
rawmq={z['case_id']:z for z in readb('../../data/mquake_v2.json.gz')['cases']}
mqdiag=[]
for r in files('generation_mq'):
 item=rawmq[r['id']]
 assert item['case_id']==r['id']
 for style in ['raw','qa']:
  for j,t in enumerate(r['results'][style]['text']):
   out=dict(id=r['id'],style=style,question=j)
   for label,key in [('old','answer'),('new','new_answer')]:
    variants=[item[key]]+item[key+'_alias']
    assert classify(t,variants)==r['results'][style][label][j]
    out[label]=int(any(re.search(r'(?<!\w)'+re.escape(v.strip().casefold())+r'(?!\w)',t.casefold()) for v in variants if v.strip()))
   mqdiag.append(out)
tab('mq_mentions',mqdiag)
# Cross-check distribution of priors and effects, no fitting.
assert len(genrows)==2100 and sum(x['behavior'] for x in genrows)==0
for k in ['F','G','P','H','I']:
 ts=tags(k)
 for t in ts:
  assert np.all(W[t][:,4] <= 192*channels[t].sum(1))
print('replay',len(old),'mq mentions',[(k,sum(x['old'] for x in mqdiag if x['style']==k),sum(x['new'] for x in mqdiag if x['style']==k)) for k in ['raw','qa']])
