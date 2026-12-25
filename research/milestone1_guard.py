"""One job only. Suspend only its worker when the temperature approaches 80 C (1 C sampling margin)."""
from pathlib import Path
import json,os,signal,subprocess,sys,time,math
P=Path('runs/milestone1')
P.mkdir(exist_ok=True)
G=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().split('0::')[-1].strip().lstrip('/')
def mem():
    d={k:(G/k).read_text().strip() for k in ['memory.max','memory.swap.max','memory.peak','memory.events']}
    assert d['memory.max']==str(5*2**30) and d['memory.swap.max']=='0'
    return d
def temp():
    t=float(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits','-i','0'],timeout=4))
    if not 0<t<110: raise RuntimeError(t)
    return t
def log(**d):
    with (P/'monitor.jsonl').open('a') as f:
        print(json.dumps(dict(time=int(time.time()),**d)),file=f)
def run(stage):
    first=temp()
    log(start=stage,temp=first,scope=mem())
    if first>=79.0:
        while temp()>69:time.sleep(2)
    peak=first
    breaks=0
    frozen=False
    stamp=time.monotonic()
    start=stamp
    with (P/'progress.log').open('a') as out:
        p=subprocess.Popen([sys.executable,'-B','-u','milestone1.py',stage],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while p.poll() is None:
                t=temp()
                peak=max(peak,t)
                if not frozen and t>=79.0:
                    os.killpg(p.pid,signal.SIGSTOP)
                    frozen=True
                    breaks+=1
                elif frozen and t<=69:
                    os.killpg(p.pid,signal.SIGCONT)
                    frozen=False
                if time.monotonic()-stamp>=60:
                    log(stage=stage,temp=t,peak=peak,breaks=breaks,paused=frozen)
                    stamp=time.monotonic()
                time.sleep(1.0 if t>=76 else 2.0)
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGKILL)
                p.wait()
        log(end=stage,code=p.returncode,peak=peak,breaks=breaks,seconds=round(time.monotonic()-start,1),scope=mem())
        if p.returncode: raise SystemExit(1)
for s in sys.argv[1:]:
    if not (P/(s+'.done')).exists(): run(s)

