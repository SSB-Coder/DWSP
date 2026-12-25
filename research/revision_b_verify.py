"""Read-only reanalysis of saved models' effects. --check never creates receipts."""
import numpy as np,sys
from revision_b_blocks import *
from revision_b_queue import order
from revision_b_audit import dataset,classify
import milestone9_results as old
import milestone9_calibration as cal

def stats(d,relations):
    rng=np.random.default_rng(931001)
    assert d.shape==(5,800)
    by=[np.where(relations==v)[0] for v in np.unique(relations)]
    assert len(by)==33 and sum(map(len,by))==800
    # Every seed pair uses exactly the same resampled subjects. Sampling with
    # replacement at both levels preserves varying cluster sizes.
    sims=[];sens=[]
    for _ in range(100):
        seeds=rng.integers(5,size=(200,5))
        cluster=rng.integers(len(by),size=(200,len(by)))
        means=d[seeds].mean(1)
        sens.extend(means.mean(1))
        numerator=np.zeros(200);denominator=np.zeros(200)
        for j,idx in enumerate(by):
            draw=np.where(cluster==j)[0]
            rows=rng.choice(idx,size=(len(draw),len(idx)))
            np.add.at(numerator,draw,means[draw[:,None],rows].sum(1))
            np.add.at(denominator,draw,len(idx))
        sims.extend(numerator/denominator)
    assert len(sims)==20000
    lo,hi=map(float,np.quantile(sims,[.025,.975]))
    return dict(mean=float(d.mean()),seeds=d.mean(1).tolist(),leave_one_out=[float(np.delete(d,i,axis=0).mean()) for i in range(5)],
        interval=[lo,hi],direction='positive' if lo>0 else 'negative' if hi<0 else 'inconclusive',
        equivalent=lo>=-2 and hi<=2,seed_only=np.quantile(sens,[.025,.975]).tolist())
def checkevent(a,b):
    assert len(a)==len(b)==18 and np.isfinite([a,b]).all()
    danger=(np.array(a)[2:10]>0)&(np.array(b)[2:10]<=0)
    event=[int(b[0]>0 and a[1]<=0<b[1] and not danger.any()),int(danger.any()),int(danger.sum())]
    assert event==old.event(a,b)[:3]
    return event
def saved(stage):
    r=require(stage)
    return list(collect({f:v for f,v in r['files'].items() if not f.endswith('_lock.gz')}))
def verify_data():
    p=verify(True)
    require('audit')
    for stage in order:require(stage)
    old.setup()
    cf=dataset()
    rel=np.array([cf[i]['requested_rewrite']['relation_id'] for i in p['cf']])
    results={};measurements={};repeat={};tags={}
    for group in ['main','controls']:
        name='validation_'+group
        q=readb(name+'_lock.gz')
        validation=saved(name)
        assert [s['id'] for s in validation]==p['validation']
        for file,checksum in q['dependencies'].items():
            assert sha256(B/(file+'.gz'))==checksum
            data=readb(file+'.gz')
            assert [r['index'] for r in data['feedback']]==old.spec['online_panel']
            for k,a in data['actions'].items():
                assert len(a)==840 and len(data['supervised'][k]['loss'])==8
                assert len(data['residual'][k]['base'])==16 and len(data['residual'][k]['refine'])==12
                assert data['supervised'][k]['drift']>0
                tag=k+file.split('_')[1]
                flags=np.array([old.event(w['before'],w['events'][tag]['after'])[:3] for w in validation])
                co={str(j):cal.fit([v['forecast'][j] for v in a[800:]],y) for j,y in zip([4,2,3],[flags[:,0],flags[:,1],flags[:,2]/8])}
                assert co==q['params'][tag]
                adj=cal.adjusted({'F':a},{'F':co})['F']
                assert [v['rank'] for v in adj[:800]]==q['ranks'][tag]
                tags[tag]=[v['layers'][0] for v in a[:800]]
                if tag in ('F2101','G2101'):
                    orig=old.read('decisions_2101.gz')['actions'][tag][:800]
                    repeat[tag]=dict(layer=sum(b['layers']==v['layers'] for b,v in zip(orig,a)),
                        action=sum(all(b[l]==v[l] for l in ['params','groups','layers','fine']) for b,v in zip(orig,a)))
        rows=saved(group+'_0')+saved(group+'_400')
        assert [r['id'] for r in rows]==p['cf'] and [r['index'] for r in rows]==list(range(800))
        assert all(set(r['events'])==set(q['ranks']) and r['before']==old.cf[i]['before'] for i,r in enumerate(rows))
        for tag,rank in q['ranks'].items():
            assert sorted(rank)==list(range(1,801))
            v=[]
            for i,r in enumerate(rows):
                t=r['events'][tag];w=t['change'][0]
                assert w['entries_changed']>0 and w['delta_l2']>0
                if tag in tags:assert w['layer']==tags[tag][i]
                v.append(checkevent(r['before'],t['after']))
            y=measurements[tag]=np.array(v)
            if tag in repeat:
                repeat[tag]['same_score_count']=sum(r['events'][tag]['after']==old.cf[i]['events'][tag]['after'] for i,r in enumerate(rows))
            results[tag]=dict(forced=y.sum(0).tolist(),selected=y[np.array(rank)<=400].sum(0).tolist(),K_expected=(y.sum(0)/2).tolist())
        del rows
    differences=np.stack([measurements['F'+str(s)][:,0]-measurements['G'+str(s)][:,0] for s in p['seeds']])*100.
    report=dict(lock=LOCK,primary=stats(differences,rel),arms=results,retrain=repeat,
        pooled_secondary=float(np.mean([*differences.mean(1),*[100*(old.values('F'+str(s),'forced')[:,1]-old.values('G'+str(s),'forced')[:,1]).mean() for s in p['old']]])))
    val=saved('conventional_tune');test=saved('conventional_test')
    assert [v['id'] for v in val]==p['validation'] and [v['index'] for v in test]==p['comparison']
    chosen=require('conventional_tune')['meta']['chosen']
    assert set(chosen)=={'F','G','FT','LoRA','rankOne','distributed'}
    conventional={}
    for k,z in chosen.items():
        names=[k+str(s) for s in p['seeds']] if k in ('F','G') else [k]
        def measures(rows,setting):
            return np.array([checkevent(r['before'],r['events'][f'{name}_{setting}']['after']) for r in rows for name in names])
        def score(setting):
            a,b,c=measures(val,setting).mean(0)
            return (2*a-1.35*b-2.04*c/8,a,-b)
        assert max(range(3),key=score)==z
        conventional[k]=dict(setting=z,rates_per100=(measures(test,z).mean(0)*100).tolist())
    assert all(r['before']==old.cf[r['index']]['before'] for r in test)
    report['conventional']=conventional
    mq=saved('generation_mq')
    assert [r['id'] for r in mq]==p['mq']
    report['mq']={f'{q}_{a}':sum(y['prefix'] for v in mq for y in v['results'][q][a]) for q in ['raw','qa'] for a in ['old','new']}
    gens=sum([saved('generation_'+str(i)) for i in (0,100,200)],[])
    assert [r['index'] for r in gens]==p['generation']
    ali=readb('aliases.gz');genstats={}
    expected={k+str(s) for k in 'FG' for s in p['seeds'][:3]}
    for r in gens:
        i=r['index'];assert r['id']==p['cf'][i] and set(r['events'])==expected
        req=cf[r['id']]['requested_rewrite']
        first=readb(block_key('main_'+str(i//400*400),i%400//5*5))['rows'][i%5]
        for tag,record in [('base',r['before']),*r['events'].items()]:
            if tag!='base':assert record['change']==first['events'][tag]['change']
            assert len(record['text'])==len(record['token_stats'])==10 and np.isfinite(record['token_stats']).all()
            def labels(target):
                return [target['str'].strip()]+ali.get(target['id'],[])
            hits=[classify(t,labels(req['target_new' if j<2 else 'target_true'])) for j,t in enumerate(record['text'])]
            clean=np.array([h['normalized'] and not h['degenerate'] for h in hits])
            if tag=='base':start=clean
            lost=int((start[2:]&~clean[2:]).sum())
            strict=int(measurements[tag][i,0]) if tag!='base' else 0
            behavior=int(clean[:2].all() and not start[:2].all() and not lost)
            genstats.setdefault(tag,[]).append([strict,behavior,behavior*strict,lost,sum(h['degenerate'] for h in hits)])
    report['generation_counts_strict_behavior_joint_lost_degenerate']={k:np.sum(a,0).tolist() for k,a in genstats.items()}
    return report
if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    report=verify_data()
    if '--check' in sys.argv:
        require('verified')
        assert readb('results.json')==report
    else:
        paths={s+'.done':sha256(B/(s+'.done')) for s in order+['audit']}
        paths['results.json']=emit('results.json',report)
        receipt('verified',paths)
    print('Verified',report['primary'])
