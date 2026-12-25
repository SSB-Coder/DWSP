"""Continue after the current seed queue has verified every fit. No polling GPU process."""
import fcntl, sys, subprocess
from revision_b_lock import *
order="pair_3101 prime_3101 pair_3107 prime_3107 pair_3111 prime_3111 pair_3119 prime_3119 pair_3121 prime_3121 pair_2101 validation_main main_0 main_400 numeric_3101 numeric_3107 numeric_3111 numeric_3119 numeric_3121 validation_controls controls_0 controls_400 conventional_tune conventional_test generation_mq generation_0 generation_100 generation_200".split()
def run():
    verify(True);require('audit')
    if sys.argv[1:]==['--after-fits']:
        # The first guard locks this same directory for its whole lifetime.
        guard=os.open(B,os.O_RDONLY)
        try:fcntl.flock(guard,fcntl.LOCK_SH)
        finally:os.close(guard)
        if (B/'PAUSE').exists():return
        for name in order[:11]:require(name)
    elif sys.argv[1:]!=['--resume']:raise SystemExit('Use --after-fits or --resume')
    for stage in order:
        if (B/'PAUSE').exists():return
        if not (B/(stage+'.done')).exists():
            rc=subprocess.call([sys.executable,'-B','revision_b_guard.py',stage])
            if (B/'PAUSE').exists() and rc in (0,75):return
            if rc:raise SystemExit(rc)
        require(stage)
    if (B/'PAUSE').exists():return
    if not (B/'verified.done').exists():
        subprocess.run([sys.executable,'-B','revision_b_verify.py'],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR=str(Path.cwd()/'.cache/matplotlib')),check=True)
    require('verified')
if __name__=='__main__':run()
