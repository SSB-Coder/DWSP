"""One audited job per scope, no writes to past runs. Start via systemd-run."""
import sys,time,ctypes,json,os,fcntl,signal,subprocess
from pathlib import Path
def main():
    stage=sys.argv[1]
    if stage not in ['pilot','score','train','confirm','traincheck']:raise ValueError(stage)
    p=Path('runs/performance_audit')
    p.mkdir(exist_ok=True)
    lock= os.open(p,os.O_RDONLY)
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    f=p/(stage+'.json')
    if f.exists():raise FileExistsError(f)
    root=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().split('0::')[-1].strip().lstrip('/')
    def stat(k):return (root/k).read_text().strip()
    assert stat('memory.max')==str(5*2**30) and stat('memory.swap.max')=='0'
    nv=ctypes.CDLL('libnvidia-ml.so.1')
    def check(n):
        if n:raise RuntimeError('NVML error '+str(n))
    check(nv.nvmlInit_v2())
    device=ctypes.c_void_p()
    check(nv.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(device)))
    def temp():
        x=ctypes.c_uint()
        check(nv.nvmlDeviceGetTemperature(device,0,ctypes.byref(x)))
        if not 0<x.value<110:raise RuntimeError('invalid temp')
        return x.value
    def room():
        avail=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))//1024
        gpu=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i','0'],timeout=4))
        return avail,gpu
    while True:
        avail,gpu=room()
        if avail>=7900 and gpu>=4800 and temp()<=69:break
        time.sleep(8)
    pid=os.getpid()
    def orphan():
        if ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0) or os.getppid()!=pid:os._exit(73)
    os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',CUDA_CACHE_DISABLE='1',DWSP_AUDIT=str(root))
    if stage.startswith("train"):os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    tick=time.monotonic
    start=tick();high=temp();stopped=None;rests=[];peak_io=0
    print('Starting',stage,avail,gpu,high,flush=True)
    # Output only a small JSON object via a pipe, drained concurrently.
    import threading
    worker=subprocess.Popen([sys.executable,'-B','-u','performance_audit.py',stage],stdout=subprocess.PIPE,preexec_fn=orphan,start_new_session=True)
    data=[]
    thread=threading.Thread(target=lambda:data.append(worker.stdout.read()))
    thread.start()
    try:
        while worker.poll() is None:
            t=temp();high=max(high,t)
            if stopped is None and t>=79:
                os.killpg(worker.pid,signal.SIGSTOP);stopped=tick()
            elif stopped is not None and t<=69:
                os.killpg(worker.pid,signal.SIGCONT);rests.append([stopped,tick()]);stopped=None
            try:
                x=Path(f'/proc/{worker.pid}/io').read_text().splitlines()
                peak_io=max(peak_io,int(next(l.split()[1] for l in x if l.startswith('write_bytes:'))))
                if peak_io>2**20:raise RuntimeError('unexpected worker I/O')
            except (FileNotFoundError,ProcessLookupError,StopIteration):pass
            time.sleep(.10 if t>=74 else .32)
    finally:
        if worker.poll() is None:os.killpg(worker.pid,signal.SIGKILL);worker.wait()
        thread.join()
    if stopped is not None:rests.append([stopped,tick()])
    info=dict(stage=stage,exit=worker.returncode,started_free_mib=[avail,gpu],max_c=high,seconds=tick()-start,
              ram_peak=int(stat('memory.peak')),swap=int(stat('memory.swap.current')),events=stat('memory.events'),
              worker_writes=peak_io,pauses=rests,paused=sum(b-a for a,b in rests))
    if not worker.returncode:info['result']=json.loads(data[0])
    else:f=p/(stage+'.failed-'+str(int(time.time()))+'.json')
    with f.open('x') as out:json.dump(info,out,separators=(',',':'),allow_nan=False)
    print('Done',stage,info['exit'],high,round(info['seconds'],1),round(info['paused'],1),peak_io,flush=True)
    raise SystemExit(worker.returncode)
if __name__=='__main__':main()
