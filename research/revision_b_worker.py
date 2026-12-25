"""Strategy B. Only invoked inside the project guard. No writes to any earlier milestone."""
from revision_b_lock import *
import sys, random, gc
def launch():
    assert os.environ.get('DWSP_NINE')
    root=Path(os.environ['DWSP_NINE'])
    assert (root/'memory.max').read_text().strip()==str(5*2**30) and (root/'memory.swap.max').read_text().strip()=='0'
    assert (Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().split('0::')[-1].strip().lstrip('/')).resolve()==root.resolve()
    stage=sys.argv[1]
    pr=verify()
    require('audit')
    assert not (B/(stage+'.done')).exists()
    import milestone9 as m
    import milestone9_train as t
    import torch, numpy as np
    torch.manual_seed(m.SEED);random.seed(m.SEED);np.random.seed(m.SEED)
    assert m.P==OLD9 and m.protocol()['cf']==pr['cf']
    print('START',stage)
    m.fit_check()
    task,_,arg=stage.partition('_')
    if task in ['pair','prime','numeric']:
        import revision_b_fit as fit
        seed=int(arg)
        assert seed in pr['seeds'] or (task=='pair' and seed==pr['repeat'])
        files,stats=fit.train(task,seed)
    else:
        import revision_b_trials as trials
        files,stats=trials.run(task,arg,pr)
    assert files
    receipt(stage,files,peak=m.peak(),**stats)
    print('DONE',stage,m.peak())
if __name__=='__main__':launch()
