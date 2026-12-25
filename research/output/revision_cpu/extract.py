"""Local extraction only. Run inside the original archive from its root. No model loads."""
import csv,io,json,sys,os,hashlib,re,unicodedata as ud
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from revision_b_blocks import collect, require, readb, verify, sha256
from revision_b_audit import norm, degen, dataset, classify, aliases
from milestone9_calibration import transform

D=Path(__file__).resolve().parent
old=Path('output/revision_b')
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
assert sha256(D/'PLAN.md')=='e6c57a4e0b7df755d616a07c3c9f77634b3996066f181149c70915e98a80a9c2'
spec=verify(True)
require('verified')
require('audit')
S=spec['seeds']
past=readb('../milestone9/protocol.json')
assert sha256('data/counterfact.json')==past['hashes']['counterfact.json']
assert spec['cf']==past['cf']
for line in (old/'SHA256SUMS').read_text().splitlines():
    h,k=line.split('  ',1)
    assert sha256(old/k)==h
def write(name,raw):
    p=D/name
    if p.exists():assert p.read_bytes()==raw,name
    else:
        f=p.with_suffix(p.suffix+'.partial')
        f.write_bytes(raw);f.replace(p)
def record(name,fs):
    write('checkpoints/'+name+'.sha256',''.join(sha256(D/k)+'  '+k+'\n' for k in fs).encode())
def saved(k):
    return collect({n:v for n,v in require(k)['files'].items() if not n.endswith('_lock.gz')})
def rows(name):
    with (old/'tables'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def pack(name,**data):
    buf=io.BytesIO()
    np.savez_compressed(buf,**data)
    write(name,buf.getvalue())
d=dataset()
def fields(i):
    a=d[i];q=a['requested_rewrite']
    return ({norm(t) for t in a['paraphrase_prompts'][1:]+a['neighborhood_prompts'][2:]},
            (norm(q['target_true']['str']),norm(q['target_new']['str'])))
def extract():
    train_h,train_a=zip(*(fields(i) for i in past['train']))
    th=set.union(*train_h);ta=set(train_a)
    hidden,pairs=zip(*(fields(i) for i in spec['cf']))
    assert len(th&set.union(*hidden))==570 and len(ta&set(pairs))==83
    clash=np.array([[bool(u&th),v in ta] for u,v in zip(hidden,pairs)])
    y=np.load(old/'paired.npz')
    ids=y['ids'];base=y['before']
    assert ids.tolist()==spec['cf']
    out=dict(ids=ids,rel=y['relations'],seeds=S,clash=clash,before=base,comparison=spec['comparison'])
    assert [d[k]['requested_rewrite']['relation_id'] for k in ids]==out['rel'].tolist()
    # Save margin signs, never model weights. Validate against original per-seed counts.
    test=list(saved('conventional_test'))
    assert [q['index'] for q in test]==spec['comparison']
    check={q['index']:q for q in test}
    for name,arms in [('main','FGP'),('controls','HI')]:
        v=readb('validation_'+name+'_lock.gz')
        val=list(saved('validation_'+name))
        assert [q['id'] for q in val]==spec['validation']
        allrows=[q for start in (0,400) for q in saved(name+'_'+str(start))]
        assert [q['id'] for q in allrows]==spec['cf']
        np.testing.assert_array_equal(base,np.array([q['before'] for q in allrows])>0)
        if name=='main':
            for i,q in check.items():
                r=allrows[i];assert q['id']==r['id'] and q['before']==r['before']
                for k in 'FG':
                    for seed in S:
                        tag=k+str(seed)
                        assert q['events'][tag+('_1' if k=='F' else '_2')]['change'][0]['layer']==r['events'][tag]['change'][0]['layer']
        else:
            out['J2']=np.array([q['events']['J2']['after'] for q in allrows])>0
        for k in arms:
            scores=[];pred=[];targets=[];rr=[]
            for seed in S:
                tag=k+str(seed)
                typ='pair' if k in 'FG' else 'prime' if k=='P' else 'numeric'
                path=typ+'_'+str(seed)+'.gz'
                assert sha256(Path('runs/revision_b')/path)==v['dependencies'][path[:-3]]
                act=readb(path)['actions'][k][:800]
                pred.append([transform([a['forecast'][j] for a in act],v['params'][tag][str(j)]) for j in (4,2)])
                targets.append([[np.array(q['before'])>0,np.array(q['events'][tag]['after'])>0] for q in val])
                scores.append(np.array([q['events'][tag]['after'] for q in allrows])>0)
                rr.append(v['ranks'][tag])
            out[k]=np.array(scores);out[k+'pred']=np.array(pred);out[k+'val']=np.array(targets)
            out[k+'rank']=np.array(rr,dtype=np.int16)
            if k in 'FG':np.testing.assert_array_equal(y['after']['FG'.index(k)],out[k])
        del allrows
    for k in 'FG':
        z=[r for r in rows('retrain') if r['tag']==k+'2101']
        assert [int(q['index']) for q in z]==list(range(800))
        out[k+'2101']=np.array([[int(r[s]) for r in z] for s in ['strict_old','strict_new']],dtype=np.int8)
    out['oldgap']=np.array(json.loads((old/'tables/audit.json').read_text())['contrasts']['forced']['seed'])
    pack('panel.npz',**out)
    record('01-panel',['panel.npz'])
    print('Checked all original panel IDs, score signs, validation labels, 200 identical baselines and 2,000 chosen layers.')
def segment(t):
    s=ud.normalize('NFKC',t).strip()
    return re.split(r'[\r\n]|[.?!](?=\s|$)',s,maxsplit=1)[0]
def canonical(t):
    return norm(t).strip(" \t'\"“”‘’()[]{}").strip()
def matches(t,names):
    return canonical(segment(t)) in names and canonical(segment(t))!=''
def stop(t,want,foil):
    return matches(t,want) and not matches(t,foil) and not degen(t)
def texts():
    tests=[(' French. The first of the three is the most important.',True),('French fries.',False),
           ('french\nNext',True),('Ｆｒｅｎｃｈ!',True),('French, English',False),('French.',True),
           ('French. French. French.',False),('Frenchman',False),('not French',False),
           ('“French”',True),('English. French',False),('French?',True),('',False)]
    for t,w in tests:assert stop(t,{'french'},{'english'})==w
    assert not stop('French.',{'french'},{'french'})
    raw=readb('aliases.gz')
    assert raw==aliases(d)
    gen={(int(r['index']),r['tag']):r for r in rows('generation')}
    ids=[];tags=['base']+[k+str(s) for s in S[:3] for k in 'FG']
    # each row: wanted segment, foil segment, repetition, frozen whole hit, original clean prefix
    for off in (0,100,200):
        name='text_'+str(off)+'.npz'
        data=[]
        for row in saved('generation_'+str(off)):
            i=row['index'];ids.append(i)
            assert row['id']==spec['cf'][i] and set(row['events'])==set(tags[1:])
            rq=d[row['id']]['requested_rewrite']
            names=[[q['str'].strip()]+raw.get(q['id'],[]) for q in (rq['target_new'],rq['target_true'])]
            labels=[set(map(canonical,z)) for z in names]
            parts=[]
            for tag in tags:
                text=(row['before'] if tag=='base' else row['events'][tag])['text']
                assert len(text)==10
                hits=[]
                for j,t in enumerate(text):
                    side=int(j>=2)
                    a=classify(t,names[side])
                    hits.append([matches(t,labels[side]),matches(t,labels[1-side]),a['degenerate'],a['normalized'],a['prefix'] and not a['degenerate']])
                h=np.array(hits)
                r=gen[i,tag]
                assert int(r['normalized'])==h[:2,3].sum() and int(r['neighbor'])==(h[2:,3]&~h[2:,2]).sum()
                assert int(r['degenerate'])==h[:,2].sum() and int(r['neighbor_prefix'])==h[2:,4].sum()
                parts.append(hits)
            data.append(parts)
        assert ids==spec['generation'][:off+100]
        pack(name,index=ids[-100:],tags=tags,bits=np.array(data,bool))
        record('02-text-'+str(off),[name])
    assert len(ids)==len(set(ids))==300
    print('All 21,000 completions rescored, 14 scorer checks, ordered cases and frozen counts verified.')
if __name__=='__main__':
    extract();texts()
