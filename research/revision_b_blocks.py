"""Immutable small checkpoints. Resume verifies run dependency, panel order and content."""
from revision_b_lock import *
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sync(path):
    for f in (path,path.parent):
        fd=os.open(f,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
def block_key(stage,off):return f'{stage}_{off:04d}.gz'
def unpack(file,stage,off,idx,dependency):
    data=readb(file)
    token=data.pop('checksum')
    assert token==digest(data) and data['lock']==LOCK and data['dependency']==dependency
    assert (data['stage'],data['offset'],data['indices'])==(stage,off,idx)
    assert [r['index'] for r in data['rows']]==idx
    return data['rows']
def blocks(stage,indices,dependency,measure):
    start=time.monotonic()
    files={}
    # Give normal filesystem writeback one block before forcing a flush.
    # Force the last checkpoint on controlled pause and at stage completion.
    pending=None
    assert len(set(indices))==len(indices)
    for off in range(0,len(indices),5):
        file=block_key(stage,off)
        idx=list(indices[off:off+5])
        if not (B/file).exists():
            if (B/'PAUSE').exists():
                if pending is not None:sync(pending)
                print('SAFE PAUSE at',stage,off,flush=True)
                raise SystemExit(75)
            res=dict(lock=LOCK,stage=stage,offset=off,indices=idx,dependency=dependency,rows=[measure(i) for i in idx])
            res['checksum']=digest(res)
            if pending is not None:sync(pending)
            emit(file,res)
            pending=B/file
        unpack(file,stage,off,idx,dependency)
        files[file]=sha256(B/file)
        if off==0 or (off+5)%25==0 or off+5>=len(indices):
            print('verified checkpoint',stage,off+len(idx),'of',len(indices),'elapsed',round(time.monotonic()-start,2),flush=True)
    if pending is not None:sync(pending)
    return files
def collect(files):
    for f,k in files.items():
        assert sha256(B/f)==k
        data=readb(f)
        token=data.pop('checksum')
        assert token==digest(data) and data['lock']==LOCK
        yield from data['rows']
