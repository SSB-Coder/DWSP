"""Opt-in, inference-only Qwen3.5 optimizations for fixed CounterFact batches."""
from contextlib import contextmanager
from statistics import mean
import torch
from torch.nn import functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5 as q35
from milestone2_eval import compiled
from milestone1 import cfrows

@contextmanager
def short_prefill():
    """One stateless 64-token chunk. No read of the zero initial state or unused final state."""
    orig=q35.torch_chunk_gated_delta_rule
    def fast(query,key,value,g,beta,chunk_size=64,initial_state=None,output_final_state=False,use_qk_l2norm_in_kernel=False,**kw):
        n=query.shape[1]
        if (torch.is_grad_enabled() or initial_state is not None or output_final_state or n>64 or chunk_size!=64
            or kw.get('cu_seqlens') is not None or not use_qk_l2norm_in_kernel):
            return orig(query,key,value,g,beta,chunk_size=chunk_size,initial_state=initial_state,output_final_state=output_final_state,use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,**kw)
        q,k,v,b,d=[x.transpose(1,2).to(torch.float32,memory_format=torch.contiguous_format) for x in (query,key,value,beta,g)]
        q=q35.l2norm(q,dim=-1,eps=1e-6)*(q.shape[-1]**-.5)
        k=q35.l2norm(k,dim=-1,eps=1e-6)
        q,k,v=[F.pad(x,(0,0,0,64-n)).unsqueeze(2) for x in (q,k,v)]
        b=F.pad(b,(0,64-n)).unsqueeze(2).unsqueeze(-1)
        d=F.pad(d,(0,64-n)).unsqueeze(2).cumsum(3)
        mask=torch.ones((64,64),device=q.device,dtype=torch.bool).triu(1)
        decay=(d.unsqueeze(4)-d.unsqueeze(3)).masked_fill(mask,float('-inf')).exp()
        u=torch.linalg.solve_triangular(((k*b)@k.transpose(-1,-2))*decay,v*b,upper=False,unitriangular=True)
        out=(((q@k.transpose(-1,-2))*decay)[:,: ,0]@u[:,:,0])[:,:,:n]
        return out.transpose(1,2).to(query.dtype,memory_format=torch.contiguous_format),None
    q35.torch_chunk_gated_delta_rule=fast
    try:yield
    finally:q35.torch_chunk_gated_delta_rule=orig

def fixed_batches(m,rows,limit=940):
    tok=m._tokenizer
    prefixes=[];locations=[];targets=[];pieces=[]
    for _,prompt,left,right in rows:
        pre=tok.encode(prompt,add_special_tokens=False)
        for text in (left,right):
            ids=tok.encode(prompt+text,add_special_tokens=False)
            assert ids[:len(pre)]==pre and len(ids)>len(pre)
            if ids[:-1] not in prefixes:prefixes.append(ids[:-1])
            k=prefixes.index(ids[:-1])
            pieces.append((len(targets),len(targets)+len(ids)-len(pre)))
            for j in range(len(pre),len(ids)):
                locations.append((k,j-1));targets.append(ids[j])
    width=max(map(len,prefixes))
    if (width*len(prefixes)>limit or len(targets)>104) and len(rows)>1:
        mid=len(rows)//2
        return fixed_batches(m,rows[:mid],limit)+fixed_batches(m,rows[mid:],limit)
    lm=m._model.model.language_model
    x=torch.tensor([s+[tok.pad_token_id]*(width-len(s)) for s in prefixes],device='cuda')
    mask=(torch.arange(width,device='cuda')[None]<torch.tensor(list(map(len,prefixes)),device='cuda')[:,None]).long()
    args=dict(config=lm.config,inputs_embeds=lm.embed_tokens(x),attention_mask=mask,past_key_values=None,position_ids=torch.arange(width,device='cuda')[None])
    masks=dict(full_attention=q35.create_causal_mask(**args),linear_attention=q35.create_recurrent_attention_mask(**args))
    yi,yj=torch.tensor(locations,device='cuda').T
    t=torch.tensor(targets,device='cuda')
    def run():
        y=lm(input_ids=x,attention_mask=masks,use_cache=False).last_hidden_state
        return m._model.lm_head(y[yi,yj]).float().log_softmax(-1).gather(1,t[:,None]).flatten()
    def decode(scores):
        scores=scores.tolist()
        values=[mean(scores[a:b]) for a,b in pieces]
        return [values[j]-values[j+1] for j in range(0,len(values),2)]
    return [(run,decode,[len(prefixes),width,len(targets)])]

@torch.no_grad()
def make_score(m,rows,mode):
    if mode=='original':return compiled(m,rows)
    batches=fixed_batches(m,rows)
    def compute():return [run() for run,_,_ in batches]
    def values(buf):return [v for y,(_,decode,_) in zip(buf,batches) for v in decode(y)]
    if mode=='graph':
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):compute()
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):out=compute()
        @torch.no_grad()
        def replay():
            # Keep inputs alive and read updated matrices in place.
            graph.replay()
            return values(out)
        return replay
    @torch.no_grad()
    def eager():return values(compute())
    return eager
