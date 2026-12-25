"""One job only. Suspend only its worker when the temperature approaches 80 C (1 C sampling margin)."""
from pathlib import Path
import json,os,signal,subprocess,sys,time,math
P=Path('runs/milestone6')
P.mkdir(exist_ok=True)
G=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().split('0::')[-1].strip().lstrip('/')
import fcntl,ctypes
# No driver process per sample. Read NVML through its local shared library.
nv=ctypes.CDLL('libnvidia-ml.so.1')
def nvcall(code):
    if code:raise RuntimeError('NVML status '+str(code))
nvcall(nv.nvmlInit_v2())
device=ctypes.c_void_p()
nvcall(nv.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(device)))
os.environ.update(CUDA_CACHE_DISABLE="1")
def scope_bytes():
    return sum(int(w.split('=')[1]) for w in (G/'io.stat').read_text().split() if w.startswith('wbytes='))
def total_bytes():
    return int(Path('/sys/block/nvme0n1/stat').read_text().split()[6])*512
def job_bytes(pid):
    return int(dict(line.split(': ') for line in Path('/proc',str(pid),'io').read_text().splitlines())['write_bytes'])

guard=open(P/'monitor.jsonl','a')
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',DWSP_SCOPE=str(G))
def mem():
    d={k:(G/k).read_text().strip() for k in ['memory.max','memory.swap.max','memory.peak','memory.events']}
    assert d['memory.max']==str(5*2**30) and d['memory.swap.max']=='0'
    return d
def temp():
    value=ctypes.c_uint()
    nvcall(nv.nvmlDeviceGetTemperature(device,0,ctypes.byref(value)))
    t=value.value
    if not 0<t<110: raise RuntimeError(t)
    return t
def log(**d):
    with (P/'monitor.jsonl').open('a') as f:
        print(json.dumps(dict(time=int(time.time()),**d)),file=f)
def run(stage):
    # Conservatively count the larger sampled value in each scope. Include prior aborted attempts.
    previous=[json.loads(x) for x in (P/'monitor.jsonl').read_text().splitlines()]
    charged=sum(max(x.get('scope_writes',0),x.get('worker_writes',0)) for x in previous if 'end' in x)
    if (P/"interruption.json").exists():charged+=json.loads((P/"interruption.json").read_text())["reserve"]
    if (P/"interruption_mmlu.json").exists():charged+=json.loads((P/"interruption_mmlu.json").read_text())["reserve"]
    if charged>=48*2**20:raise RuntimeError('Cumulative write budget reached')
    start_disk=total_bytes();start_scope=scope_bytes();proc_bytes=0
    first=temp()
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i','0'],timeout=4))
    avail=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))//1024
    while free<4800 or avail<7900:
        time.sleep(15)
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i','0'],timeout=4))
        avail=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))//1024
    log(start=stage,temp=first,scope=mem(),host_free=avail,gpu_free=free)
    first=temp()
    if first>=79.0:
        while temp()>69:time.sleep(2)
    peak=first
    breaks=0
    frozen=False
    stamp=time.monotonic()
    start=stamp
    def stop_if_orphaned():
        # Linux parent death signal. A lost guard cannot leave an active GPU worker.
        if ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0) or os.getppid()!=guardpid:os._exit(73)
    guardpid=os.getpid()
    with (P/'progress.log').open('a') as out:
        p=subprocess.Popen([sys.executable,'-B','-u','milestone6.py',stage],stdout=out,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=stop_if_orphaned)
        try:
            while p.poll() is None:
                t=temp()
                try:proc_bytes=max(proc_bytes,job_bytes(p.pid))
                except (ProcessLookupError,FileNotFoundError):pass
                if max(proc_bytes,scope_bytes()-start_scope)>min(12*2**20,48*2**20-charged):
                    raise RuntimeError('12 MiB write budget reached, leaving completed checkpoints intact')
                peak=max(peak,t)
                if not frozen and t>=79.0:
                    os.killpg(p.pid,signal.SIGSTOP)
                    frozen=True
                    breaks+=1
                elif frozen and t<=69:
                    os.killpg(p.pid,signal.SIGCONT)
                    frozen=False
                if time.monotonic()-stamp>=110:
                    log(stage=stage,temp=t,peak=peak,breaks=breaks,paused=frozen,scope_writes=scope_bytes()-start_scope,worker_writes=proc_bytes,device_writes=total_bytes()-start_disk)
                    stamp=time.monotonic()
                time.sleep(.12 if t>=76 else .5)
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGKILL)
                p.wait()
        log(end=stage,code=p.returncode,peak=peak,breaks=breaks,seconds=round(time.monotonic()-start,1),scope=mem(),scope_writes=scope_bytes()-start_scope,worker_writes=proc_bytes,device_writes=total_bytes()-start_disk)
        if p.returncode: raise SystemExit(1)
for s in sys.argv[1:]:
    if not (P/(s+'.done')).exists(): run(s)




