"""Independent checks on the supplement against the local source archives. No fitting."""
import os,sys,math,hashlib,collections,csv,json,unicodedata as ud
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from revision_b_blocks import require,collect,readb,verify
from revision_b_audit import dataset,degen,norm
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
D=Path(__file__).resolve().parent
O=D.parent/'revision_b'
s=verify(True)
require('verified')
def table(k,root=D):
    with (root/'tables'/(k+'.csv')).open() as f:return list(csv.DictReader(f))
def same(a,b,tol=1e-7):assert abs(float(a)-float(b))<=tol,(a,b)
for r in table('efficacy'):
    t=next(x for x in table('controllers',O) if x['arm']==r['arm'] and x['mode']=='forced')
    for col in ['strict','n','harm','lost','at_risk','primed_pre_pct']:same(r[col],t[col])
    same(t['primed_post_pct'],r['primed_after_pct'])
    for col,k in [('source','source_pct'),('flip','para_flip_pct')]:same(int(r[col])*100/int(r['n']),t[k])
diag={(q['tag'],q['target']):q for q in table('diagnostics',O) if q['kind']=='adjusted'}
for r in table('brier_seeds'):
    q=diag[r['arm']+r['seed'],r['target']]
    same(r['brier'],q['brier'])
    z=(int(q['TP'])+int(q['FN']))/800
    same(z,r['test_rate']);same(z*(1-z),r['constant_test'])
    same(z*(1-z)+(float(r['validation_rate'])-z)**2,r['constant_validation'])
p=np.load(D/'panel.npz');assert p['ids'].tolist()==s['cf']
data=dataset();orig=readb('../milestone9/protocol.json')
def keys(i):
    a=data[i];r=a['requested_rewrite']
    yield ('answer',norm(r['target_true']['str']),norm(r['target_new']['str']))
    for text in a['paraphrase_prompts'][1:]+a['neighborhood_prompts'][2:]:yield ('text',norm(text))
train={x for i in orig['train'] for x in keys(i)}
keep=[j for j,i in enumerate(s['cf']) if train.isdisjoint(keys(i))]
assert keep==np.where(~p['clash'].any(1))[0].tolist()
def files(stage):return collect({k:h for k,h in require(stage)['files'].items() if '_lock' not in k})
main=[q for i in (0,400) for q in files('main_'+str(i))]
for q in files('conventional_test'):
    a=main[q['index']]
    assert a['id']==q['id'] and a['before']==q['before']
assert [q['index'] for q in files('conventional_test')]==s['comparison']
assert require('conventional_tune')['meta']['chosen']==dict(F=1,G=2,rankOne=1,distributed=1,FT=0,LoRA=0)
def success(q,k):
    a=q['before'];b=q['events'][k]['after']
    return b[0]>0 and a[1]<=0<b[1] and all(x<=0 or y>0 for x,y in zip(a[2:10],b[2:10]))
ctrl=[q for i in (0,400) for q in files('controls_'+str(i))]
for r in table('contrasts'):
    idx=dict(full=range(800),screened=keep,eligible=[i for i,q in enumerate(main) if q['before'][1]<=0],unscaled200=s['comparison'])[r['sample']]
    arm=r['arm']
    cc=main if arm in ('P','G') else ctrl
    hits=[sum(success(main[j],'F'+str(seed)) for seed in s['seeds'] for j in idx),
          sum(success(cc[j],arm if arm=='J2' else arm+str(seed)) for seed in s['seeds'] for j in idx)]
    same(r['subjects'],len(idx));same(r['gap'],(hits[0]-hits[1])*20/len(idx))
    same(r['F_success'],hits[0]*20/len(idx));same(r['other_success'],hits[1]*20/len(idx))
frozen=readb('results.json')['primary']
same(table('contrasts')[0]['lo'],frozen['interval'][0]);same(table('contrasts')[0]['hi'],frozen['interval'][1])
# Alternate implementation of first-segment matching with a character scan.
def tidy(t):
    return ' '.join(ud.normalize('NFKC',t).casefold().split()).strip(" '\"“”‘’()[]{}")
def first(t):
    u=ud.normalize('NFKC',t).strip()
    for j,x in enumerate(u):
        if x in '\n\r' or (x in '.!?' and (j+1==len(u) or u[j+1].isspace())):return tidy(u[:j])
    return tidy(u)
ali=readb('aliases.gz')
def labels(t):return {tidy(x) for x in [t['str']]+ali.get(t['id'],[])}-{''}
cases={(int(r['index']),r['tag']):r for r in table('stop_cases')}
c=collections.Counter();allids=set();count=0
for off in (0,100,200):
    for q in files('generation_'+str(off)):
        i=q['index'];rq=data[q['id']]['requested_rewrite'];a=labels(rq['target_new']);b=labels(rq['target_true'])
        for tag,sample in [('base',q['before']),*q['events'].items()]:
            words=sample['text'];count+=len(words)
            good=[first(w) in ((a-b) if j<2 else (b-a)) and not degen(w) for j,w in enumerate(words)]
            if tag=='base':ref=good
            lost=sum(old and not new for old,new in zip(ref[2:],good[2:]))
            r=cases[i,tag]
            valid=all(good[:2]) and not all(ref[:2]) and lost==0
            pref=tag!='base' and success(main[i],tag)
            for key,z in dict(source=good[0],paraphrase=good[1],pair=all(good[:2]),neighbor_hits=sum(good[2:]),
                at_risk=sum(ref[2:]),lost=lost,behavior=valid,strict=pref,joint=pref and valid).items():same(r[key],z)
            if all(good[:2]):
                print('Pair',tag,i,q['id'],rq['target_new']['str'],[w[:62] for w in words[:2]],'risk/lost',sum(ref[2:]),lost)
                allids.add(i)
            if valid:c[tag[0],bool(sum(ref[2:]))]+=1
assert count==21000 and len(allids)==3
assert c=={('F',False):2,('G',False):1,('G',True):1}
assert sum(int(r['at_risk']) for r in cases.values() if r['tag']=='base')==66
print('PASS: all 21,000 continuations and 2,100 records cross-checked. Independent case, score, selection, forecast and primary-result checks passed.')
