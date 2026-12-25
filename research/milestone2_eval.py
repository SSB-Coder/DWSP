"""Evaluate locked actions using actual BF16 updates and exact rollback."""
from milestone2_policy import *
from dwsp_cf_experiment import nkl
from dwsp_cf_editor import optimize_edit
from pathlib import Path

def compiled(m,rows,limit=940):
    # Right-padded causal batch. Project only the target positions, once per unique prefix.
    tok=m._tokenizer
    seqs=[];targets=[];loc=[];pieces=[]
    for row in rows:
        pre=tok.encode(row[1],add_special_tokens=False)
        for a in row[2:]:
            ids=tok.encode(row[1]+a,add_special_tokens=False)
            assert ids[:len(pre)]==pre and len(ids)>len(pre)
            if ids[:-1] not in seqs:seqs.append(ids[:-1])
            idx=seqs.index(ids[:-1])
            pieces.append((len(targets),len(targets)+len(ids)-len(pre)))
            for j in range(len(pre),len(ids)):
                loc.append((idx,j-1));targets.append(ids[j])
    width=max(map(len,seqs))
    if (width*len(seqs)>limit or len(targets)>104) and len(rows)>1:
        a=compiled(m,rows[:len(rows)//2],limit);b=compiled(m,rows[len(rows)//2:],limit)
        return lambda:a()+b()
    def gpu(v):return torch.tensor(v,device='cuda')
    x=gpu([s+[tok.pad_token_id]*(width-len(s)) for s in seqs])
    mask=(torch.arange(width,device='cuda')[None]<gpu(list(map(len,seqs)))[:,None]).long()
    yi,yj=gpu(loc).T
    t=gpu(targets)
    @torch.no_grad()
    def measure():
        out=m._model.model.language_model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state
        raw=m._model.lm_head(out[yi,yj]).float()
        if len(rows[0])==3:
            a=(raw.argmax(1)==t).tolist()
            return [a[i:j] for i,j in pieces]
        scores=raw.log_softmax(-1).gather(1,t[:,None]).flatten().tolist()
        values=[mean(scores[i:j]) for i,j in pieces]
        return [values[k]-values[k+1] for k in range(0,len(values),2)]
    return measure
def measure_for(m,c,idx,zs):
    if idx<200:
        return compiled(m,cfrows(c,False))
    item=zs[c['case_id']]
    return compiled(m,[('src',item['src'].rstrip(),' '+c['new']),('rephrase',item['rephrase'].rstrip(),' '+c['new']),('loc',item['loc'].rstrip()+'?',' '+item['loc_ans'].strip())])

@torch.no_grad()
def generate_text(m,prompts,length=8):
    tok=m._tokenizer
    saved=tok.padding_side;tok.padding_side='left'
    try:
        seq=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
        val=m._model.generate(input_ids=seq.input_ids,attention_mask=seq.attention_mask,do_sample=False,
                 max_new_tokens=length,pad_token_id=tok.pad_token_id,use_cache=True)
        return tok.batch_decode(val[:,seq.input_ids.shape[1]:],skip_special_tokens=True)
    finally:tok.padding_side=saved

def evaluation():
    fit_check()
    s,D=frozen();cs=cases();zs=read(Path('data/zsre_mend_eval.json'))
    champion=s['champion']
    transfer=['oldF']+[k+str(seed) for k in DIRECT for seed in SEEDS]
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for start in range(0,300,5):
            dest=P/f'outcome_{start}.gz'
            if dest.exists():
                assert [e['id'] for e in get(dest)]==[c['case_id'] for c in cs[start:start+5]]
                continue
            block=[]
            for i in range(start,start+5):
                c=cs[i];d=D[i]
                assert d['id']==c['case_id']
                ev=signals(m,c,norms)
                saved=get(P/f'features_{i//20*20}.gz')[i%20]
                assert (torch.tensor(saved['feat'],device='cuda')-ev[0]).abs().max()<.001
                trial=measure_for(m,c,i,zs)
                a=trial();row=dict(id=d['id'],before=a,policies={})
                if i<200:
                    plus=compiled(m,c['groups']['counterfact_plus'])
                    row['plus']=plus()
                if i in (0,1,2,3,4,200,201):
                    ref=cfscore(m,c,False)[0] if i<200 else zs_score(m,c,zs)[0]
                    row['reference']=ref
                    print('reference',i,max(abs(b-v) for b,v in zip(a,ref)) if i<200 else int(a!=ref))
                if i in s['greedy']:
                    prompts=[x[1] for x in cfrows(c,False)[:2]]
                    row['greedy']=generate_text(m,prompts)
                for v in (s['models'] if i<200 else transfer):
                    req=d['arms'][v]
                    if not (req['matched'] or req['natural'] or v==champion or (i in s['comparison'] and v=='oldF')):continue
                    parts=materialize(m,c,ev,req)
                    with patch(m,parts) as delta:
                        b=trial()
                        event=dict(after=b,change=delta)
                        if i<200:
                            event.update(outcome(a,b))
                            if v in [champion,'oldF']:event['plus']=plus()
                        if i in s['greedy'] and v==champion:event['greedy']=generate_text(m,prompts)
                        row['policies'][v]=event
                if i%10==0:assert trial()==a
                block.append(row)
            put(dest,block)
            print('evaluated',start+5,'of 300','peak',peak())
    return dict(peak=peak(),digest=[sha(P/f'outcome_{i}.gz') for i in range(0,300,5)])


def external():
    from dwsp_locality_mmlu import prepare,score
    fit_check()
    s,D=frozen()
    cs=cases();v=s['champion']
    general=mmlu_items()
    assert [x['id'] for x in general]==protocol()['mmlu']
    output=[];results={}
    with GPUModels(controller=False) as m:
        model=activate(m)
        norms=layer_norms(m)
        for i in range(300,320):
            c=cs[i];item=c['multi']
            ev=signals(m,c,norms)
            parts=materialize(m,c,ev,D[i]['arms'][v])
            prompts=[q.rstrip() for q in item['questions']]
            def measure():
                return dict(text=generate_text(m,prompts,10),single=generate_text(m,[c['groups']['rewrite'][0][1]],8))
            b=measure()
            with patch(m,parts) as change:a=measure()
            output.append(dict(id=c['case_id'],subject=c['subject'],old=c['old'],new=c['new'],questions=prompts,
                 gold=[item['new_answer']]+item['new_answer_alias'],before=b,after=a,delta=change))
            tick(i-299,20)
        put(P/'multi.gz',output)
        batches,letters=prepare(m._tokenizer,general)
        base=score(model,batches,letters)
        for i in s['general']:
            c=cs[i]
            ev=signals(m,c,norms)
            parts=materialize(m,c,ev,D[i]['arms'][v])
            with patch(m,parts):results[str(i)]=score(model,batches,letters)
        assert score(model,batches,letters)==base
    return dict(peak=peak(),ids=[r['id'] for r in general],gold=[g['gold'] for g in general],base=base,after=results,arm=v)
@torch.no_grad()
def boolcheck():
    spec,_=frozen()
    from copy import deepcopy
    import dwsp_locality_train as n
    sys.path.insert(0,'.cache/boolq-reader')
    import duckdb
    assert sha(n.BOOLQ)==protocol()['hashes']['boolq_validation.parquet']
    rows=duckdb.sql("SELECT passage, question, answer FROM 'data/boolq_validation.parquet'").fetchall()
    order=sorted(range(len(rows)),key=lambda i:len(rows[i][0]))
    assert len(order)==3270
    y=torch.tensor([rows[i][2] for i in order])
    d=n.load_model()
    adapters={}
    key=spec['best']
    # Score the adapted text head and the unmodified d1 text head from the same pass.
    adapters[spec['champion']]=restore_tag(key,SEEDS[0]).model.head
    held=[];idx=[];native=d._run
    length=sys.modules[d.__class__.__module__]._length
    def intercept(items):
        idx[:]=sorted(range(len(items)),key=lambda j:length(items[j]),reverse=True)
        return native(items)
    d._run=intercept
    tap=d.head.register_forward_pre_hook(lambda mod,args:held.append(args))
    scores={k:[] for k in ['base',*adapters]}
    for i in range(0,len(order),4):
        held.clear()
        requests=[(rows[j][0],{'q':{'type':'noul','instructions':rows[j][1].rstrip('?')+'?'}}) for j in order[i:i+4]]
        ans=d.system_one_batch(requests)
        assert len(held)==1
        base=torch.tensor([q['answers']['q']['noul'] for q in ans])
        for v,h in [('base',d.head),*adapters.items()]:
            z=h(*held[0])[torch.tensor(idx).argsort()]
            pred=((z[:,1]-z[:,0])/1.6663223505020142).sigmoid().cpu()
            if v=='base':assert (pred-base).abs().max()<.00005
            scores[v].extend(pred.tolist())
        held.clear()
        if i%400==0:tick(i,3270)
    tap.remove()
    result={v:int(((torch.tensor(p)>=.5)==y).sum()) for v,p in scores.items()}
    put(P/'boolq.gz',dict(scores=scores,gold=y.tolist(),ids=order))
    return dict(peak=peak(),right=result)




def request_loss(m,c,row):
    _,prompt,new,_=row
    record=encode_prompt(m._tokenizer,prompt,c['subject'],new)
    ids=record['input'];pos=record['prefix_length']
    out=m._model(input_ids=ids[:,:-1],logits_to_keep=ids.shape[1]-pos,use_cache=False).logits[0]
    return F.cross_entropy(out.float(),ids[0,pos:])

@contextmanager
def dense_delta(m,j,delta):
    w=m.matrix(j);old=w.detach().clone()
    try:
        with torch.no_grad():
            w.add_(delta.to(w.dtype))
            diff=w.float()-old.float()
            assert diff.isfinite().all() and diff.norm()>0
            info=dict(layer=j,entries_changed=int(diff.count_nonzero()),delta_l2=float(diff.norm()),relative_l2=float(diff.norm()/old.float().norm()))
            del diff
        yield [info]
    finally:
        with torch.no_grad():
            w.copy_(old)
            assert torch.equal(w.view(torch.int16),old.view(torch.int16))

def adjust(m,c,method):
    # Layer 18. Direct SGD on the physical BF16 matrix or a trainable rank-four addition.
    j=18;layer=m.layers()[j].mlp.down_proj;w=layer.weight
    prompts=c['groups']['rewrite']+c['groups']['seen_paraphrase']
    losses=[]
    if method=='FT':
        before=w.detach().clone()
        w.requires_grad_(True)
        try:
            for step in range(6):
                loss=request_loss(m,c,prompts[step%2])
                grad=torch.autograd.grad(loss,w)[0].float()
                losses.append(float(loss.detach()))
                with torch.no_grad():
                    w.sub_((grad/grad.norm().clamp_min(1e-8)*.25).to(w.dtype))
                    del grad
            delta=w.detach().float()-before.float()
        finally:
            with torch.no_grad():w.copy_(before)
            w.requires_grad_(False)
    else:
        torch.manual_seed(SEED+c['case_id'])
        A=nn.Parameter(.012*torch.randn(4,w.shape[1],device='cuda'))
        B=nn.Parameter(torch.zeros(w.shape[0],4,device='cuda'))
        opt=torch.optim.AdamW([A,B],lr=.008)
        def hook(mod,args,out):return out+((args[0].detach().float()@A.T)@B.T).to(out.dtype)
        h=layer.register_forward_hook(hook)
        try:
            for step in range(6):
                opt.zero_grad(set_to_none=True)
                loss=request_loss(m,c,prompts[step%2]);loss.backward()
                opt.step();losses.append(float(loss.detach()))
        finally:h.remove()
        delta=(B@A).detach()
    return delta,losses
class GradientMap(nn.Module):
    """Small residual gradient-factor transforms for the local MEND-style baseline."""
    def __init__(self):
        super().__init__()
        self.down=nn.Linear(8192,16,bias=False)
        self.up=nn.Linear(16,8192,bias=False)
        nn.init.zeros_(self.up.weight)
        self.logscale=nn.Parameter(torch.tensor(0.))
    def forward(self,key,v):
        x=torch.cat([unit(key),unit(v)])*32.
        q=x+self.up(F.relu(self.down(x)))
        return unit(q[:6144]),unit(q[6144:]),self.logscale.clamp(-1.,1.).exp()
def mend_train(m,norms):
    net=GradientMap().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    j=18;losses=[]
    for i in random.Random(SEED+26).sample(range(400),48):
        c=dev('train',i)
        x,g=loggrad(m,c,c['groups']['rewrite'][0])
        key,vec,scale=net(x[j,0],g[j,0])
        def hook(mod,args,out):
            shift=((args[0].detach().float()@key)[...,None]*vec)*scale*.035*norms[j]
            return out+shift.to(out.dtype)
        h=m.layers()[j].mlp.down_proj.register_forward_hook(hook)
        try:
            opt.zero_grad(set_to_none=True)
            loss=request_loss(m,c,c['groups']['seen_paraphrase'][0])
            assert loss.isfinite();loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append([i,float(loss.detach())])
        finally:h.remove()
    path=M/'gradient_map.safetensors'
    save_file(net.state_dict(),str(path))
    save(P/'gradient_map.json',dict(losses=losses,path=str(path),hash=sha(path)))
    return net.eval().requires_grad_(False)
def baselines():
    fit_check()
    spec,ds=frozen()
    cs=cases()
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        if (P/'gradient_map.json').exists():
            info=read(P/'gradient_map.json')
            assert sha(info['path'])==info['hash']
            net=GradientMap().cuda()
            net.load_state_dict(load_file(info['path']))
            net.eval().requires_grad_(False)
        else:net=mend_train(m,norms)
        for k,i in enumerate(spec['comparison']):
            dest=P/f'baseline_{i}.gz'
            if dest.exists():continue
            c=cs[i]
            trial=compiled(m,cfrows(c,False))
            base=trial();result={}
            main=get(P/f'outcome_{i//5*5}.gz')[i%5]
            assert main['before']==base
            def record(v,changes,losses=None):
                b=trial()
                result[v]=dict(after=b,change=changes,loss=losses,**outcome(base,b))
            for method in ['FT','LoRA']:
                delta,loss=adjust(m,c,method)
                with dense_delta(m,18,delta) as info:record(method,info,loss)
                del delta
            ev=signals(m,c,norms)
            key,vec,scale=net(ev[1][18,0],ev[2][18,0])
            part=(dict(layer=18,key=key,vector=vec),float(scale*.035*norms[18]))
            with patch(m,[part]) as info:record('gradientMap',info)
            g=c['groups'];prompts=g['rewrite']+g['seen_paraphrase']
            # Single association, regularized gate using two reference prompts as local covariance.
            fitted=optimize_edit(m,c['subject'],prompts,g['seen_neighbors'],18,'subject')
            with patch(m,[(fitted,1.)]) as info:record('rankOne',info,fitted['loss'])
            # Orthogonalize the edit against the span of the two visible reference keys.
            refs=ev[3][18]
            key=fitted['key']
            null=key-refs.T@torch.linalg.pinv(refs@refs.T)@(refs@key)
            with patch(m,[({**fitted,'key':null},1.)]) as info:record('nullSpace',info)
            # Share the fitted residual across layers. Recompute gates after each change.
            from dwsp_cf_editor import capture_inputs,edit_key
            with ExitStack() as stack:
                changes=[]
                for j in [14,16,18]:
                    examples=[encode_prompt(m._tokenizer,q[1],c['subject']) for q in prompts+g['seen_neighbors']]
                    keys=capture_inputs(m._model,m.layers()[j].mlp.down_proj,examples)
                    key=edit_key([keys[t][examples[t]['subject']] for t in range(2)],[v[-32:] for v in keys[2:]])
                    edit=dict(layer=j,key=key,vector=fitted['vector'])
                    changes.extend(stack.enter_context(patch(m,[(edit,1/3)])))
                record('distributed',changes)
            assert trial()==base
            put(dest,dict(id=c['case_id'],before=base,edits=result))
            print('Baseline subjects',k+1,peak())
    return dict(peak=peak(),cases=spec['comparison'],methods=list(result))

def confirm():
    fit_check()
    s,D=frozen();cs=cases();zs=read(Path('data/zsre_mend_eval.json'))
    selected=s['champion']
    tests=[]
    with GPUModels(controller=False) as m:
        activate(m);norms=layer_norms(m)
        for i in list(range(0,200,10))+list(range(200,300,10)):
            row=get(P/f'outcome_{i}.gz')[0]
            c=cs[i]
            trial=measure_for(m,c,i,zs)
            assert row['id']==c['case_id']
            a=trial()
            ev=signals(m,c,norms)
            parts=materialize(m,c,ev,D[i]['arms'][selected])
            with patch(m,parts) as diff:b=trial()
            event=row['policies'][selected]
            def drift(x,y):
                if i<200:return max(abs(l-r) for l,r in zip(x,y,strict=True))
                return sum(l!=r for left,right in zip(x,y,strict=True) for l,r in zip(left,right,strict=True))
            assert trial()==a
            tests.append(dict(i=i,id=row['id'],before=drift(a,row['before']),after=drift(b,event['after']),sameChange=event['change']==diff))
    return dict(peak=peak(),checks=tests)

