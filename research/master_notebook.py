"""One DWSP lab notebook. Run with --check, or call append_section() with new cells.

The first import reads saved outputs, never executes them. Later additions must
preserve every earlier cell, output, section boundary and digest.
"""
from pathlib import Path
from copy import deepcopy
import ast, base64, fcntl, hashlib, json, os, re, sys, tempfile
import nbformat
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
MASTER = ROOT / "DWSP_master.ipynb"
ARCHIVE = ROOT / "archive/milestone_01"
RUNS = ROOT / "runs"
BUNDLE = ROOT / "archive/milestone_01.zip"

def original_bytes(filename):
    with ZipFile(BUNDLE) as z:
        return z.read(filename)


def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(value):
    return hashlib.sha256(value).hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()

def cells_hash(cells):
    # Stable across Jupyter's string vs list-of-lines serialization.
    return digest(canonical(nbformat.reads(json.dumps(dict(nbformat=4,nbformat_minor=5,
        metadata={},cells=cells)), as_version=4).cells))

def read(p):
    return json.loads(p.read_bytes())

def rel(p):
    return str(p.relative_to(ROOT))

def text(c):
    return ''.join(c["source"])

def marker(name):
    return f'<a id="{name}"></a>'

def note(name, words):
    return dict(cell_type="markdown", id=name, metadata={}, source=words.strip().splitlines(keepends=True))

def freeze(cell, milestone):
    m = cell['metadata']
    m.update(editable=False, deletable=False, dwsp_milestone=milestone)
    if cell["cell_type"]=="code":
        tags=m.setdefault('tags',[])
        if 'skip-execution' not in tags:
            tags.append('skip-execution')
        ui=m.setdefault('jupyter',{})
        ui['source_hidden']=True
        out=cell.get('outputs',[])
        # Leave all plots, result tables and case disclosures visible.
        rich=any(set(o.get('data',{})) & {'image/png','text/markdown','text/html'} for o in out)
        if not rich and (len(out)>3 or len(str(out))>3200):
            ui['outputs_hidden']=True
        elif rich:
            ui['outputs_hidden']=False
            m['scrolled']=False
    return cell

def schema(book):
    ids=[c.get('id') for c in book['cells']]
    require(None not in ids and len(set(ids))==len(ids),'Missing or duplicate cell IDs')
    nbformat.validate(book)

def seal(book, section_id, title, start, number):
    records=book['metadata']['dwsp']['sections']
    require(re.fullmatch(r'[a-z0-9_-]+', section_id) and title.strip(), 'Invalid section title or ID')
    require(not any(s['id']==section_id for s in records),'That section has already been saved')
    require(number>=1 and (not records or number>=records[-1]['milestone']), 'Milestones must be chronological')
    for cell in book['cells'][start:]:
        freeze(cell,number)
    records.append(dict(id=section_id,title=title,milestone=number,start=start,end=len(book['cells']),
                        sha256=cells_hash(book['cells'][start:])))

def verify(book, originals=True):
    schema(book)
    meta=book['metadata']['dwsp']
    pos=0
    sections=meta['sections']
    require(sections and sections[0]['id']=='milestone-01','Missing first milestone')
    for s in sections:
        require(s['start']==pos and pos<s['end']<=len(book['cells']), 'Broken section boundary')
        block=book['cells'][pos:s['end']]
        require(cells_hash(block)==s['sha256'],f"Protected section {s['id']} changed. No write permitted.")
        pos=s['end']
    require(len(book['cells'])==pos,'Unregistered cells detected. Preserve them before appending.')
    if originals:
        with ZipFile(BUNDLE) as bundle:
            require(sorted(bundle.namelist())==sorted(meta['source_files']), 'Unexpected ZIP inventory')
        for filename,h in meta['source_files'].items():
            require(digest(original_bytes(filename))==h, f'Changed original {filename}')
        for filename in meta['executions']:
            batch=[c for c in book['cells'] if c['metadata'].get('dwsp_origin',{}).get('file')==filename]
            source=json.loads(original_bytes(filename))['cells']
            require(len(batch)==len(source),f'Missing cells in {filename}')
            for j,(a,b) in enumerate(zip(batch,source)):
                origin=a['metadata']['dwsp_origin']
                require(origin['index']==j and origin['original_id']==b['id'],filename)
                require(a['cell_type']==b['cell_type'] and text(a)==text(b),filename)
                for key in ['outputs','execution_count','attachments']:
                    require(a.get(key)==b.get(key),f'{filename} cell {j+1} changed {key}')
    cells=book['cells'][:sections[0]['end']]
    out=[o for c in cells for o in c.get('outputs',[])]
    png=[digest(base64.b64decode(''.join(o['data']['image/png']))) for o in out if 'image/png' in o.get('data',{})]
    require(len(png)==49 and len(set(png))==46,'Graph mismatch')
    require(sum(o['output_type']=='error' for o in out)==1,'Historical error mismatch')
    toc='\n'.join(text(c) for c in cells if c['cell_type']=='markdown')
    for k in range(1,20):
        dest=f'phase-{k:02}'
        require(marker(dest) in toc and f'](#{dest})' in toc, dest)
    return dict(sections=len(sections),total_cells=len(book['cells']),original_files=len(meta['source_files']),
                original_cells=sum('dwsp_origin' in c['metadata'] for c in cells),
                code_cells=sum(c['cell_type']=='code' for c in cells),outputs=len(out),
                original_pngs=len(png),distinct_pngs=len(set(png)))

def initial():
    with ZipFile(BUNDLE) as bundle:
        paths=[ROOT/name for name in bundle.namelist()]
    source={int(p.name[:2]):p for p in paths if p.parent==ARCHIVE}
    def saved(p):
        return json.loads(original_bytes(rel(p)))
    require(sorted(source)==list(range(1,18)), 'Expected 17 archived source notebooks')
    executed={i:p for i,p in source.items() if i>=15}
    for p in (p for p in paths if p.parent==RUNS):
        index=0 if p.name=='01_weight_editing_executed.ipynb' else int(p.name[:2])
        require(index not in executed, 'Ambiguous executed notebook')
        executed[index]=p
    require(sorted(executed)==list(range(18)), 'Missing run')
    for n in range(1,15):
        rows=lambda p:[(c['cell_type'],text(c)) for c in saved(p)['cells']]
        require(rows(source[n])==rows(executed[n]),f'Source differs from saved run {n}')
    assignments=ast.parse((ROOT/'build_research_report.py').read_text()).body
    phases=next(ast.literal_eval(x.value) for x in assignments if isinstance(x,ast.Assign)
                and getattr(x.targets[0],'id','')=='PHASES')[:19]
    meta=deepcopy(saved(source[17])['metadata'])
    meta['dwsp']=dict(sections=[],executions=[rel(p) for p in executed.values()],
        source_files={rel(p):digest(original_bytes(rel(p))) for p in sorted(set(source.values())|set(executed.values()))})
    cells=[]
    book=dict(nbformat=4,nbformat_minor=5,metadata=meta,cells=cells)
    cells.append(note('dwsp-index',marker('contents')+"""
# DWSP · Decision models in weight space programming

**Master research notebook** &nbsp; · &nbsp; LiquidAI d1-Omni-600M → Qwen3.5-2B-Base

Can a System One model decide which weights to change, how much to change them and when to leave a model alone?

[Milestone 1](#milestone-01) &nbsp; · &nbsp; [Final comparison](#phase-17) &nbsp; · &nbsp; [Persistence](#phase-19) &nbsp; · &nbsp; [Decision traces](#traces-01) &nbsp; · &nbsp; [HTML report](DWSP_research_report.html)

> **Reading the record**  
> All results below are saved outputs. Expand folded code or logs to inspect them. Individual experiments originally ran in separate kernels under resource limits. Avoid **Run All** and **Clear All Outputs** on this historical record. Use the notebook outline to move between milestones. Future results belong at the end of this file.
"""))
    cells.append(note('intro-m01',marker('milestone-01')+"""
# Milestone 1 · Can d1 direct weight edits?

**Phases 01–19** &nbsp; · &nbsp; December 2026 &nbsp; · &nbsp; RTX 3050 6 GB

d1 learned to rank layers and set continuous edit parameters. A fixed executor converted those decisions and Qwen measurements into reversible weight changes. At the same edit budget, the single-layer controller caused fewer regressions than the earlier selector and also delivered fewer successful edits.

| Final comparison on fresh cases | Strict successes | Harmful edits | Individual nearby answers lost |
|:---|---:|---:|---:|
| A · six-option selector | 27 / 100 | 41 | 70 |
| F · direct, one layer | 15 / 100 | 17 | 32 |
| H · two layers | 18 / 100 | 25 | 51 |
| I · three layers | 20 / 100 | 36 | 67 |

A strict CounterFact success requires a win on the requested wording, a new win on the hidden paraphrase and preservation of every previously correct hidden neighbor. Each policy could choose 100 of 200 subjects. These are answer preferences under local evaluation rules. The test does not establish a general knowledge gain.

F retained 13 of 15 isolated successes after ten cumulative changes. It achieved zero strict transfers in 50 zsRE edits. The effect of pretraining alone remains unresolved.

### Guide to the experiments
"""+'\n\n| Phase | Investigation | Main finding or purpose |\n|---|---|---|\n'+
        '\n'.join(f'| [{i:02}](#phase-{i:02}) | [{a}](#phase-{i:02}) | {b} |' for i,(a,b,_) in enumerate(phases,1))+
        '\n\n[Interrupted pilot and source inventory](#appendix-01)'))
    for k in [*range(1,18),0]:
        path=executed[k]
        for j,raw in enumerate(saved(path)['cells']):
            n=18 if k==17 and j>=6 and j<8 else 19 if k==17 and j>=8 else k
            if k==0 and j==0:
                manifest='\n'.join(f'| {i:02}{"–19" if i==17 else ""} | [{p.name}]({rel(p)}) | '+(
                    f'[Saved execution]({rel(executed[i])})' if i<15 else 'Included in source')+' |' for i,p in sorted(source.items()))
                cells.append(note('appendix-01',marker('appendix-01')+"""
## Milestone 1 appendix · Provenance

[Back to contents](#contents)

The first 14 source notebooks have the same code and Markdown as their completed runs. Each appears once with its recorded results. The final three already contain their outputs. Cell metadata records the original file, cell index and ID. Execution counts restart where a new kernel was used. The PNGs are carried directly in the original outputs.

| Phase | Archived notebook | Output file |
|---|---|---|
"""+manifest+"""

### Interrupted execution · d1-2B

The first loading attempt stopped with a kernel decorator error. Its cells, error and unexecuted remainder are preserved for diagnosis. It contributes no performance score.

[Original failed execution]("""+rel(path)+')'))
            elif k>0 and (j==0 or (k==17 and j in (6,8))):
                title,finding,summary=phases[n-1]
                cells.append(note(f'm01-phase-{n:02}',marker(f'phase-{n:02}')+
                    f'\n## Phase {n:02} · {title}\n\n**{finding}**\n\n'+summary+
                    f'\n\n[Back to contents](#contents) &nbsp; · &nbsp; [Saved notebook]({rel(path)})'))
            if k==17 and j==12:
                cells.append(note('trace-index-01',marker('traces-01')+
                    '\n### Milestone 1 decision records\n\nSelect a subject below to see its original decision table. [Back to contents](#contents)'))
            c=deepcopy(raw)
            c['id']=f'm01-{k:02}-{j:03}'
            c['metadata']['dwsp_origin']=dict(file=rel(path),index=j,original_id=raw['id'],phase=n or 1)
            cells.append(c)
    cells.append(note('end-m01',"""## End of Milestone 1

The error above belongs to the interrupted d1-2B attempt. The completed d1-Omni study is recorded in [Phases 1–19](#milestone-01).

[Back to contents](#contents) &nbsp; · &nbsp; [Research report](DWSP_research_report.html)"""))
    seal(book,'milestone-01','Feasibility of direct control',0,1)
    verify(book)
    return book

def extended(book,number,section_id,title,cells):
    """Create an in-memory candidate. Callers supply finalized Jupyter cells."""
    verify(book)
    new=deepcopy(book)
    start=len(book['cells'])
    prior=new['metadata']['dwsp']['sections'][-1]['milestone']
    heading='#' if number>prior else '##'
    require(cells and len(cells)>0,'No evidence cells supplied')
    new['cells'].append(note('section-'+section_id,marker(section_id)+
        f'\n{heading} Milestone {number} · {title}\n\n[Back to contents](#contents)'))
    for i,c in enumerate(deepcopy(cells)):
        require('dwsp_origin' not in c['metadata'],'Reserved metadata')
        c['id']=f'{section_id}-cell-{i:04}'
        new['cells'].append(c)
    seal(new,section_id,title,start,number)
    require(new['cells'][:start]==book['cells'],'Earlier cells changed')
    verify(new)
    return new

def store(new, old_bytes):
    # Verify a complete replacement on the same filesystem before renaming it.
    directory=os.open(ROOT,os.O_RDONLY)
    try:
        fcntl.flock(directory,fcntl.LOCK_EX)
        raw=canonical(new)+b'\n'
        verify(json.loads(raw))
        if old_bytes is not None:
            previous=json.loads(old_bytes)
            require(new['cells'][:len(previous['cells'])]==previous['cells'],'Changed original prefix')
            require(new['metadata']['dwsp']['sections'][:-1]==previous['metadata']['dwsp']['sections'],'History changed')
        with tempfile.NamedTemporaryFile(dir=ROOT, prefix='.dwsp-',delete=False) as f:
            temp=Path(f.name)
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        try:
            require(temp.read_bytes()==raw,'Write verification failed')
            if old_bytes is None:
                os.link(temp,MASTER)  # Exclusive creation, will never replace an existing master.
            else:
                require(MASTER.read_bytes()==old_bytes,'Master changed during update')
                os.replace(temp,MASTER)
        finally:
            temp.unlink(missing_ok=True)
    finally:
        os.close(directory)

def append_section(number,section_id,title,cells):
    """Append a completed research section without a second notebook."""
    previous=MASTER.read_bytes()
    store(extended(json.loads(previous),number,section_id,title,cells),previous)

def check():
    book=read(MASTER)
    print(verify(book))
    # Exercise the actual append and refusal paths without writing a test record.
    n=book['metadata']['dwsp']['sections'][-1]['milestone']+1
    test=extended(book,n,'check-only','In-memory check',[nbformat.v4.new_markdown_cell('test')])
    require(test['cells'][:len(book['cells'])]==book['cells'],'Append changed history')
    for c in test['cells']:
        if c.get('outputs'):
            c['outputs']=[]
            break
    try:
        verify(test)
    except ValueError as err:
        require('Protected section' in str(err),str(err))
    else:
        raise RuntimeError('A removed output passed verification')
    print('Append test passed. Clearing a saved output was rejected.')

if __name__=='__main__':
    if sys.argv[1:]==['--init']:
        require(not MASTER.exists(),'The master already exists. Use --check or append_section().')
        store(initial(),None)
    elif sys.argv[1:]!=['--check']:
        raise SystemExit('Use --check to verify the existing master notebook.')
    check()

