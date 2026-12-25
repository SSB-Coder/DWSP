"""Paired train-only perturbations and greedy text supervision. No M7 test outcomes."""
from milestone8 import *
from milestone2_results import starts

LEVELS=(-1.1,0.,1.1)
def feedback_actions():
    path=SEVEN/'decisions_2101.gz'
    assert sha(SEVEN/'freeze7.done')==protocol()['previous_lock']
    assert sha(path)==read(SEVEN/'freeze7.done')['digests'][0]
    pool=get(path)['feedback']
    assert [v['index'] for v in pool]==protocol()['online_panel']
    return {v['index']:v for v in pool}

def dose8():
    fit_check()
    spec=protocol(); panel=spec['dose']
    assert len(set(panel))==160
    old=feedback_actions()
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for off in range(0,len(panel),5):
            path=P/f'dose_{off}.gz'
            if path.exists():
                assert [t['index'] for t in get(path)]==panel[off:off+5]
                continue
            block=[]
            for pos,i in enumerate(panel[off:off+5],off):
                c=dev('train',i)
                assert i<400 and old[i]['id']==spec['train'][i]==c['case_id']
                source='MN'[pos%2]
                parent=old[i]['events'][source]['action']
                assert parent['mode']=='sparse'
                rows=cfrows(c,False)
                assert len(rows)==10
                prompts=[r[1].rstrip() for r in rows[:4]]
                targets=[r[2].strip() for r in rows[:4]]
                ev=signals(m,c,norms);evaluate=compiled(m,rows)
                def generate():return generate_text(m,prompts,12)
                orig=evaluate();text=generate();initial=trajectory(m,c)
                hits=[starts(s,[gold]) for s,gold in zip(text,targets,strict=True)]
                trials=[]
                for u in LEVELS:
                    a=deepcopy(parent);a['params'][0][10]=u
                    with patch(m,action6(m,c,ev,a)) as delta:
                        margins=evaluate();answer=generate();post=trajectory(m,c)
                    match=[starts(s,[gold]) for s,gold in zip(answer,targets,strict=True)]
                    trials.append(dict(action=a,delta=delta[0],margins=margins,text=answer,hits=match,trajectory=post,**outcome(orig,margins)))
                    assert evaluate()==orig
                assert len({t['delta']['strength'] for t in trials})==3
                block.append(dict(index=i,id=c['case_id'],source=source,before=orig,text=text,hits=hits,initial=initial,prompts=prompts,targets=targets,trials=trials))
            put(path,block)
            print('paired train cases',off+5,'of',len(panel),'peak',peak())
    return dict(files=[sha(P/f'dose_{off}.gz') for off in range(0,len(panel),5)],levels=LEVELS)
