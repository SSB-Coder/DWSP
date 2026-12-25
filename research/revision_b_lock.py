"""Shared local lock and atomic receipts for DWSP Strategy B."""
import json, hashlib, gzip, os, time
from pathlib import Path
B=Path('runs/revision_b')
OLD9=Path('runs/milestone9')
LOCK='d8a13773ac0377768e644f8bd400d779456bdd70373714ca6d768dce2531e777'
def sha256(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(all_files=False):
    f=B/'SHA256SUMS'
    assert sha256(f)==LOCK
    for line in f.read_text().splitlines():
        digest,name=line.split('  ',1)
        if all_files or name.startswith(('runs/','milestone')):assert sha256(name)==digest,name
    return json.loads((B/'panels.json').read_bytes())
def readb(f):
    x=(B/f).read_bytes()
    return json.loads(gzip.decompress(x) if str(f).endswith('.gz') else x)
def emit(f,data):
    path=B/f
    raw=json.dumps(data,separators=(',',':'),allow_nan=False,ensure_ascii=False).encode()
    if path.suffix=='.gz':raw=gzip.compress(raw,compresslevel=5,mtime=0)
    if path.exists():
        assert path.read_bytes()==raw,('existing evidence differs',path)
        return sha256(path)
    tmp=path.with_suffix('.partial')
    tmp.write_bytes(raw)
    tmp.replace(path)
    return sha256(path)
def require(stage):
    q=readb(stage+'.done')
    assert q['lock']==LOCK and q['stage']==stage
    for k,v in q['files'].items():assert sha256(B/k)==v,k
    return q
def receipt(stage,files,**meta):
    return emit(stage+'.done',dict(lock=LOCK,stage=stage,files=files,meta=meta,code={f.name:sha256(f) for f in sorted(Path('.').glob('revision_b*.py'))}))
