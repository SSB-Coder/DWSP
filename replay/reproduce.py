"""Offline, model-free replay of the primary result. Run with Python and NumPy."""
import csv, json
from pathlib import Path
import numpy as np

# Exact sampling code from the original verifier, including batch size and draw order.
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

def main():
    if not __debug__:
        raise RuntimeError('Run without -O to retain validation checks')
    here=Path(__file__).resolve().parent
    data=np.load(here/'paired.npz',allow_pickle=False)
    before=data['before']
    after=data['after']
    assert before.shape==(800,18) and after.shape==(2,5,800,18)
    assert data['seeds'].tolist()==[3101,3107,3111,3119,3121]
    assert len(np.unique(data['ids']))==800
    lost=(before[:,2:10]&~after[:,:,:,2:10]).sum(-1)
    success=after[:,:,:,0]&~before[:,1]&after[:,:,:,1]&(lost==0)
    f,g=success
    assert [int((f&~g).sum()),int((~f&g).sum())]==[296,222]
    assert success.sum((1,2)).tolist()==[726,652]
    assert (lost>0).sum((1,2)).tolist()==[744,815]
    assert lost.sum((1,2)).tolist()==[1269,1312]
    out=stats(100.*(f.astype(float)-g),data['relations'])
    expected=json.loads((here/'results.json').read_text())['primary']
    for key,val in expected.items():
        if isinstance(val,(str,bool)): assert val==out[key]
        else: np.testing.assert_allclose(out[key],val,rtol=0,atol=1e-12)
    print(json.dumps(out,indent=2))
    rows=list(csv.DictReader((here/'tables/generation.csv').open()))
    unique={(r['tag'],r['index']) for r in rows}
    assert len(unique)==len(rows)==2100
    indices={int(r['index']) for r in rows if r['tag']=='base'}
    assert len(indices)==300
    for r in rows:
        i=int(r['index'])
        assert i in indices and data['ids'][i]==int(r['case_id'])
        assert int(r['behavior'])==int(r['normalized'])==int(r['neighbor'])==0
        if r['tag']!='base':
            a='FG'.index(r['tag'][0])
            seed=data['seeds'][:3].tolist().index(int(r['tag'][1:]))
            assert success[a,seed,i]==int(r['strict'])
    for arm,counts in zip('FG',[[148,52,32,9,7,0,113],[124,67,42,14,7,0,126]]):
        obs=[sum(int(r[k]) for r in rows if r['tag'].startswith(arm)) for k in
              ('strict','source','paraphrase','both','prefix_both_strict','behavior','prefix_lost')]
        assert obs==counts
        print(arm,'strict / source / paraphrase / both / both & strict / complete / neighbor starts lost',obs)
    print('PASS: paired estimates, interval, selected generation-panel indices and recorded counts')
if __name__=='__main__': main()
