"""One guarded thermal job per 5 GiB / zero-swap systemd scope."""
import ctypes as ct,sys,os,time,json,fcntl,signal,threading,subprocess,hashlib,gzip
from pathlib import Path
clock=time.monotonic
P=Path('runs/thermal_audit')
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
def run(stage,extra):
    assert stage in ['train0','train1','retest0','retest1']
    assert (not extra and stage.startswith('train')) or (stage.startswith('retest') and len(extra)==1 and extra[0] in list('BCDE'))
    P.mkdir(exist_ok=True)
    lock=os.open(P,os.O_RDONLY);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dst=P/(stage+'.json.gz')
    if dst.exists():raise FileExistsError(dst)
    root=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().split('0::')[-1].strip().lstrip('/')
    def stat(k):return (root/k).read_text().strip()
    assert stat('memory.max')==str(5*2**30) and stat('memory.swap.max')=='0'
    gpu=GPU()
    while True:
        avail=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))//1024
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i','0'],timeout=5))
        if avail>=7900 and free>=4800 and gpu.temp()<=69:break
        time.sleep(8)
    pid=os.getpid()
    def bind():
        if ct.CDLL(None).prctl(1,signal.SIGKILL,0,0,0) or os.getppid()!=pid:os._exit(73)
    os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',CUDA_CACHE_DISABLE='1',DWSP_THERMAL=str(root),HF_HUB_DISABLE_PROGRESS_BARS='1')
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8",PYTORCH_ALLOC_CONF="garbage_collection_threshold:0.55")
    started=clock();peak=gpu.temp();dots=[];rests=[];pause=None;writes=0;error=None;data=[]
    programs={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ['thermal_train_guard.py','thermal_train.py','thermal_guard.py','thermal_worker.py','audit_training.py','performance_audit.py','audit_scoring.py']}
    print('Start',stage,avail,free,peak,flush=True)
    worker=subprocess.Popen([sys.executable,'-B','-u','thermal_train.py',stage,*extra],stdout=subprocess.PIPE,preexec_fn=bind,start_new_session=True)
    thread=threading.Thread(target=lambda:data.extend(worker.stdout))
    thread.start()
    def terminate(*args):raise InterruptedError('guard received SIGTERM')
    signal.signal(signal.SIGTERM,terminate)
    try:
        while worker.poll() is None:
            t=gpu.temp();peak=max(peak,t);now=clock()
            if t>=78 and pause is None:
                os.killpg(worker.pid,signal.SIGSTOP);pause=now
            elif pause is not None and t<=69:
                os.killpg(worker.pid,signal.SIGCONT);rests.append([pause,now]);pause=None
            if t>=80 or (pause and now-pause>120) or now-started>1800:raise RuntimeError('thermal/time abort')
            if not dots or now-dots[-1][0]>=.2:
                dots.append([round(now,5),t,*gpu.more()])
                try:
                    lines=Path(f'/proc/{worker.pid}/io').read_text().splitlines()
                    writes=max(writes,int(next(l.split()[1] for l in lines if l.startswith('write_bytes:'))))
                    if writes>2**20:raise RuntimeError('worker writes exceeded limit')
                except (FileNotFoundError,ProcessLookupError,StopIteration):pass
            time.sleep(.055 if t>=73 else .108)
    except BaseException as ex:
        error=repr(ex)
    finally:
        if worker.poll() is None:os.killpg(worker.pid,signal.SIGKILL);worker.wait()
        thread.join()
    if pause:rests.append([pause,clock()])
    result=dict(allocator=os.environ['PYTORCH_ALLOC_CONF'],stage=stage,extra=extra,source=programs,free_mib=[avail,free],exit=worker.returncode,error=error,
                peak=peak,seconds=clock()-started,ram=int(stat('memory.peak')),swap=int(stat('memory.swap.current')),events=stat('memory.events'),writes=writes,
                stops=rests,samples=dots,records=[json.loads(line) for line in data])
    if worker.returncode or error:dst=P/(stage+'.failed-'+str(int(time.time()))+'.json.gz')
    with dst.open('xb') as f:f.write(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    print('Done',dst,len(data),peak,round(result['seconds'],1),'s',writes,'worker bytes',len(rests),'stops',error,flush=True)
    if worker.returncode or error:sys.exit(1)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
