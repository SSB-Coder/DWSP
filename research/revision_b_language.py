"""Generation on an untouched text subset of the already scored CF panel."""
from revision_b_trials import *
from revision_b_audit import classify
from milestone2_eval import generate_text

@torch.no_grad()
def metrics(m,rows):
    # Mean log p of the designated full completion and the first target token's rank and probability.
    tok=m._tokenizer
    items=[];spans=[];targets=[];loc=[]
    for _,prompt,answer,_ in rows:
        pre=tok.encode(prompt,add_special_tokens=False)
        ids=tok.encode(prompt+answer,add_special_tokens=False)
        assert len(ids)>len(pre) and ids[:len(pre)]==pre
        spans.append((len(targets),len(targets)+len(ids)-len(pre)))
        for j in range(len(pre),len(ids)):
            targets.append(ids[j]);loc.append((len(items),j-1))
        items.append(ids[:-1])
    width=max(map(len,items))
    if len(rows)>1 and (width*len(rows)>780 or len(loc)>65):
        k=len(rows)//2
        return metrics(m,rows[:k])+metrics(m,rows[k:])
    x=torch.tensor([i+[tok.pad_token_id]*(width-len(i)) for i in items],device='cuda')
    mask=(torch.arange(width,device='cuda')[None]<torch.tensor(list(map(len,items)),device='cuda')[:,None]).long()
    pos,cols=torch.tensor(loc,device='cuda').T
    t=torch.tensor(targets,device='cuda')
    out=m._model.model.language_model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state
    logits=m._model.lm_head(out[pos,cols]).float()
    ranks=1+(logits>logits.gather(1,t[:,None])).sum(1)
    logp=logits.log_softmax(-1).gather(1,t[:,None]).flatten()
    return [[int(ranks[i]),float(logp[i].exp()),float(logp[i:j].mean())] for i,j in spans]
def run(stage,arg,pr):
    assert arg in ('mq','0','100','200')
    act,dep=locked(pr,'main')
    cases=m9.cases();al=readb('aliases.gz')
    tags=[k+str(s) for s in pr['seeds'][:3] for k in 'FG']
    ids=list(range(1000,1050)) if arg=='mq' else pr['generation'][int(arg):int(arg)+100]
    assert classify('Sega '*12,['Sega'])['degenerate'] and not classify('Segal',['Sega'])['prefix']
    with m9.GPUModels(controller=False) as m:
        m9.activate(m);norms=m9.layer_norms(m)
        def case(i):
            c=cases[i]
            if i>=1000:
                item=c['multi'];assert item['case_id']==pr['mq'][i-1000]
                out={}
                for key in ('raw','qa'):
                    prompts=[q.rstrip() if key=='raw' else 'Question: '+q.rstrip()+'\nAnswer:' for q in item['questions']]
                    text=generate_text(m,prompts,32)
                    out[key]=dict(text=text,old=[classify(t,[item['answer']]+item['answer_alias']) for t in text],
                                  new=[classify(t,[item['new_answer']]+item['new_answer_alias']) for t in text])
                return dict(index=i,id=c['case_id'],results=out)
            assert c['case_id']==pr['cf'][i]
            rows=m9.cfrows(c,False)
            assert len(rows)==10
            prompts=[r[1].rstrip() for r in rows]
            def sample():
                text=generate_text(m,prompts,32)
                return dict(text=text,token_stats=metrics(m,rows))
            base=sample()
            signals=m9.signals(m,c,norms);events={}
            for tag in tags:
                with m9.patch(m,m9.action6(m,c,signals,act[tag][i])) as change:
                    events[tag]=dict(**sample(),change=change)
            return dict(index=i,id=c['case_id'],before=base,events=events)
        files=blocks(stage,ids,dep,case)
    return files,dict(count=len(ids),arms=['before'] if arg=='mq' else tags,dependency=dep)
