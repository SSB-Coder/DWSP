"""Short, separate d1 rounds with identical allocation settings on every arm."""
from thermal_worker import Timer,hashed,stage
from performance_audit import fit_check
import audit_training as a
import gc,sys,torch,os
from torch.optim.optimizer import register_optimizer_step_post_hook

def block():
    assert os.environ['PYTORCH_ALLOC_CONF']=='garbage_collection_threshold:0.55'
    torch.manual_seed(4761)
    fit_check()
    torch.use_deterministic_algorithms(True)
    x,c,_,_,hist,clean=a.p4.inputs4(False)
    groups=a.p4.sets4(hist,clean)
    x=a.graph_input(x)
    node=[]
    hashes=a.read(a.P/'develop6.done')['files']
    for i in range(0,520,20):
        path=a.P/f'dev_{i}.npz'
        assert a.sha(path)==hashes[i//20]
        with a.np.load(path) as z:node.append(z['fine'])
    node=torch.tensor(a.np.concatenate(node),device='cuda').float()/127
    node=((node-node[:400].mean((0,1,2)))/node[:400].std((0,1,2)).clamp_min(.001)).clamp(-5,5)
    dyn=a.dynamic(x,node,32)
    a.measure(x,c,groups,'E',1,2101,False)
    confirm=stage.startswith('retest')
    n=int(stage[-1])
    seq='A'+sys.argv[2] if confirm else 'ACFEDB'
    if n:seq=seq[::-1]
    seed=[2101,2111,2107,2117][n+2*confirm]
    ref=None
    tasks=[('M',1),('E',2),('G',0)]
    if confirm:tasks+=[('M',0),('E',1),('G',2)]
    for k in seq:
        gc.collect();torch.cuda.empty_cache()
        timer=Timer(k)
        hook=register_optimizer_step_post_hook(timer.pace)
        log=[];retries=torch.cuda.memory_stats()['num_alloc_retries']
        try:
            for name,j in tasks:
                rec,vec=a.measure(dyn if name=='M' else x,c,groups,name,j,seed,False)
                log.append([name,j,rec['digest'],rec['loss']])
                del vec
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        finally:hook.remove()
        assert timer.units==44*len(log)
        stats=torch.cuda.memory_stats()
        digest=timer.finish(n,dict(seed=seed,checks=log,digest=hashed(log),retries=stats['num_alloc_retries']-retries,oom=stats['num_ooms'],reserved=torch.cuda.max_memory_reserved()//2**20))
        if ref is None:ref=digest
        assert ref==digest,'training mismatch'

if __name__=='__main__':block()
