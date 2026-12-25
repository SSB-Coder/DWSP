"""Single-fact comparators. ROME and MEMIT inspired local fits, not official ports."""
from milestone9_eval import *
from milestone2_eval import dense_delta,adjust,optimize_edit
from dwsp_cf_editor import capture_inputs,edit_key,encode_prompt
from contextlib import ExitStack
import time

def stamp():
    torch.cuda.synchronize()
    return time.monotonic()

def baselines9():
    fit_check()
    locked9()
    spec=protocol()
    cs=cases()
    panel=spec['comparison']
    assert len(set(panel))==len(panel)==200
    methods=['FT','LoRA','rankOne','distributed']
    hashes=[]
    with GPUModels(controller=False) as m:
        activate(m)
        for off in range(0,len(panel),5):
            path=P/f'baseline_{off}.gz'
            indices=panel[off:off+5]
            if path.exists():
                assert [r['index'] for r in get(path)]==indices
                hashes.append(sha(path))
                continue
            block=[]
            for i in indices:
                c=cs[i]
                trial=compiled(m,cfrows(c,True))
                base=trial()
                assert base==getrow(i)['before']
                result={}
                def record(v,changes,losses=None,shared=0.):
                    elapsed=stamp()-start+shared
                    result[v]=dict(after=trial(),change=changes,loss=losses,fit_apply_seconds=elapsed)
                for method in methods[:2]:
                    start=stamp()
                    delta,loss=adjust(m,c,method)
                    with dense_delta(m,18,delta) as info:record(method,info,loss)
                    del delta
                    assert trial()==base
                g=c['groups'];prompts=g['rewrite']+g['seen_paraphrase']
                start=stamp()
                fitted=optimize_edit(m,c['subject'],prompts,g['seen_neighbors'],18,'subject')
                fit=stamp()-start
                with patch(m,[(fitted,1.)]) as info:record('rankOne',info,fitted['loss'])
                assert trial()==base
                start=stamp()
                with ExitStack() as stack:
                    changes=[]
                    for j in [14,16,18]:
                        examples=[encode_prompt(m._tokenizer,q[1],c['subject']) for q in prompts+g['seen_neighbors']]
                        keys=capture_inputs(m._model,m.layers()[j].mlp.down_proj,examples)
                        key=edit_key([keys[t][examples[t]['subject']] for t in range(2)],[v[-32:] for v in keys[2:]])
                        edit=dict(layer=j,key=key,vector=fitted['vector'])
                        changes.extend(stack.enter_context(patch(m,[(edit,1/3)])))
                    record('distributed',changes,shared=fit)
                assert trial()==base
                block.append(dict(index=i,id=c['case_id'],before=base,events=result))
            put(path,block)
            hashes.append(sha(path))
            print('matched editors',off+5,'of',len(panel),peak())
    return dict(peak=peak(),files=hashes,methods=methods,lock=sha(P/'freeze9.done'))
