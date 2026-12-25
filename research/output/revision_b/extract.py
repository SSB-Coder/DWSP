"""Extract the portable input from verified blocks. Run only from an intact local archive."""
import sys, json, csv, platform, hashlib
from pathlib import Path
from importlib import metadata
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from revision_b_blocks import *
from revision_b_audit import dataset
basepath=Path(__file__).resolve().parent
p=verify(True)
require('verified')
def put(name,buf):
    path=basepath/name
    if path.exists():
        if path.read_bytes()!=buf: raise RuntimeError('Refusing to replace '+name)
    else: path.write_bytes(buf)
def rows(name):
    return list(collect({n:h for n,h in require(name)['files'].items() if '_lock.gz' not in n}))
x=rows('main_0')+rows('main_400')
assert [r['id'] for r in x]==p['cf']
d=dataset()
import io
mem=io.BytesIO()
np.savez_compressed(mem,ids=p['cf'],seeds=p['seeds'],
    relations=[d[i]['requested_rewrite']['relation_id'] for i in p['cf']],
    before=np.array([r['before'] for r in x])>0,
    after=np.array([[[r['events'][k+str(s)]['after'] for r in x] for s in p['seeds']] for k in 'FG'])>0)
put('paired.npz',mem.getvalue())
put('results.json',(B/'results.json').read_bytes())
packages=sorted({str(r.metadata['Name'])+'=='+r.version for r in metadata.distributions()},key=str.lower)
put('environment.txt',('# Python '+platform.python_version()+' / '+platform.system()+' '+platform.machine()+'\n# NVIDIA RTX 3050 6GB Laptop GPU, driver 620.85.02\n# Environment inventory. Some builds require vendor package indexes.\n'+'\n'.join(packages)+'\n').encode())
