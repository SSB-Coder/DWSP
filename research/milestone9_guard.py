"""One guarded thermal job per 5 GiB / zero-swap systemd scope."""
import ctypes as ct,sys,os,time,json,fcntl,signal,threading,subprocess,hashlib,gzip
from pathlib import Path
clock=time.monotonic
P=Path('runs/milestone9')
class Util(ct.Structure):
    _fields_=[('gpu',ct.c_uint),('memory',ct.c_uint)]
class GPU:
    def __init__(self):
        self.n=ct.CDLL('libnvidia-ml.so.1')
        self.d=ct.c_void_p()
        if self.n.nvmlInit_v2() or self.n.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(self.d)):raise RuntimeError('NVML unavailable')
    def temp(self):
        x=ct.c_uint()
        if self.n.nvmlDeviceGetTemperature(self.d,0,ct.byref(x)) or not 1<=x.value<=100:raise RuntimeError('temperature lost')
        return x.value
    def more(self):
        u=Util();p=ct.c_uint()
        return [None if self.n.nvmlDeviceGetUtilizationRates(self.d,ct.byref(u)) else u.gpu,
                None if self.n.nvmlDeviceGetPowerUsage(self.d,ct.byref(p)) else p.value]
P.mkdir(exist_ok=True)
lock=os.open(P,os.O_RDONLY)
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def log(**d):
    with (P/'monitor.jsonl').open('a') as f:print(json.dumps(dict(time=int(time.time()),**d),separators=(',',':')),file=f)
def run(stage):
    if (P/(stage+'.done')).exists():return
    if (P/'PAUSE').exists():raise SystemExit(0)
    if (P/'monitor.jsonl').exists() and sum(json.loads(r).get('writes',0) for r in (P/'monitor.jsonl').read_text().splitlines() if '"end":' in r)>=48*2**20:raise RuntimeError('write budget')
    root=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().split('0::')[-1].strip().lstrip('/')
    def stat(k):return (root/k).read_text().strip()
    assert stat('memory.max')==str(5*2**30) and stat('memory.swap.max')=='0'
    gpu=GPU()
    while True:
        if (P/'PAUSE').exists():raise SystemExit(0)
        avail=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))//1024
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i','0'],timeout=5))
        if avail>=7900 and free>=4800 and gpu.temp()<=69:break
        time.sleep(8)
    pid=os.getpid()
    def bind():
        if ct.CDLL(None).prctl(1,signal.SIGKILL,0,0,0) or os.getppid()!=pid:os._exit(73)
    os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',CUDA_CACHE_DISABLE='1',DWSP_NINE=str(root),HF_HUB_DISABLE_PROGRESS_BARS='1')
    os.environ['PYTORCH_ALLOC_CONF']='garbage_collection_threshold:0.55'
    start=last=clock();peak=gpu.temp();writes=rests=0;hold=None;cool=pace=0.;nextio=start;lastgo=start
    log(start=stage,cap=int(stat('memory.max')),swapcap=int(stat('memory.swap.max')),free=[avail,free],temp=peak,code_hash={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('.').glob('milestone9*.py')})
    with (P/'progress.log').open('a') as out:
        p=subprocess.Popen([sys.executable,'-u','-B','milestone9.py',stage],stdout=out,stderr=subprocess.STDOUT,preexec_fn=bind,start_new_session=True)
        try:
            while p.poll() is None:
                now=clock();t=gpu.temp();peak=max(peak,t)
                if t>=80:raise RuntimeError('temperature abort')
                if hold is None and t>=78:
                    os.killpg(p.pid,signal.SIGSTOP);hold=now;rests+=1
                elif hold is not None:
                    if t<=69:
                        os.killpg(p.pid,signal.SIGCONT);cool+=now-hold;hold=None;lastgo=now
                elif t>=73 and now-lastgo>=.32:
                    os.killpg(p.pid,signal.SIGSTOP)
                    time.sleep([.04,.08,.16,.30,.53][t-73])
                    t=gpu.temp();peak=max(peak,t)
                    if t>=80:raise RuntimeError('temperature abort')
                    if t>=78:hold=now;rests+=1
                    else:
                        os.killpg(p.pid,signal.SIGCONT);lastgo=clock();pace+=lastgo-now
                if now>=nextio:
                    nextio=now+.6
                    try:
                        x=Path(f'/proc/{p.pid}/io').read_text().splitlines()
                        writes=max(writes,int(next(l.split()[1] for l in x if l.startswith('write_bytes:'))))
                    except (FileNotFoundError,ProcessLookupError,StopIteration):pass
                    if writes>12*2**20:raise RuntimeError('worker write limit')
                if now-last>90:
                    log(stage=stage,temp=t,paused=hold is not None,peak=peak,rests=rests,io=writes);last=now
                time.sleep(.055 if t>=72 else .15)
        finally:
            if p.poll() is None:os.killpg(p.pid,signal.SIGKILL);p.wait()
            log(end=stage,exit=p.returncode,seconds=round(clock()-start,2),peak=peak,ram=int(stat('memory.peak')),swap=int(stat('memory.swap.current')),writes=writes,rests=rests,cool=round(cool,2),pace=round(pace,2))
        if p.returncode or not (P/(stage+'.done')).exists():raise SystemExit(p.returncode or 1)
for stage in sys.argv[1:]:run(stage)
