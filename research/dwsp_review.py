"""Offline review of DWSP. No experiment imports or model execution.

Run .venv/bin/python -B dwsp_review.py for validation or add --lab for
a transient Jupyter view. The historical notebook is never saved by this tool.
"""
from pathlib import Path
from functools import lru_cache
import base64, gzip, html, json, os, re, sys
from statistics import mean
from master_notebook import ROOT, MASTER, BUNDLE, read, verify, digest, require
import nbformat

P=ROOT/'runs/milestone1'
ARMS='ABCDEFGSHI'

def get(path):
    with gzip.open(P/path,'rt') as f:
        return json.load(f)

def outcome(a,b):
    require(len(a)>=10 and len(b)>=10,'Incomplete neighbor margins')
    lost=sum(old>0 and new<=0 for old,new in zip(a[2:10],b[2:10]))
    return int(b[0]>0 and a[1]<=0 and b[1]>0 and lost==0),int(lost>0),lost

def verify_scores(book):
    cells={c['id']:c for c in book['cells']}
    def table(cell,output):
        s=''.join(cells['m01-17-'+cell]['outputs'][output]['data']['text/markdown'])
        return [[field.strip() for field in line.strip('|').split('|')] for line in s.splitlines() if line.startswith('|')][2:]
    lock=read(P/'freeze.done')
    require(digest((P/'decisions.json').read_bytes())==lock['hash'],'Decision digest mismatch')
    protocol=read(P/'protocol.json')
    require(digest((P/'protocol.json').read_bytes())==read(P/'register.done')['sha'],'Protocol changed')
    for filename,expected in protocol['hashes'].items():
        require(digest((ROOT/'data'/filename).read_bytes())==expected,filename)
    ds=read(P/'decisions.json')
    require(len(ds)==300 and [d['id'] for d in ds]==protocol['cf']+[z[0] for z in protocol['zs']],'Subject order mismatch')
    rows=[get(f'outcomes/{i}.gz') for i in range(300)]
    require(all(d['id']==r['id'] for d,r in zip(ds,rows)),'Outcome order mismatch')
    cf={}; zs={}
    choices={v:[] for v in ARMS}
    for v in ARMS:
        results=[]
        for i,r in enumerate(rows[:200]):
            e=outcome(r['before'],r[v]['after'])
            require(e==tuple(r[v][k] for k in ('strict','harm','lost')),f'CounterFact {i} {v}')
            if ds[i][v]['matched']:
                choices[v].append(i)
                results.append(e)
        cf[v]=[len(results),*map(sum,zip(*results))]
        require(len(results)==100,'CounterFact budget')
        z=[]
        for d,r in zip(ds[200:],rows[200:]):
            if not d[v]['matched']:
                continue
            a,b=r['before'],r[v]['after']
            require(all(a) and all(b),'Missing token scores')
            lost=sum(x and not y for x,y in zip(a[2],b[2],strict=True))
            z.append((all(b[0]) and all(b[1]) and not all(a[1]) and not lost,lost))
        zs[v]=[len(z),*map(sum,zip(*z))]
        require(len(z)==50,'zsRE budget')
    require(cf=={r[0]:list(map(int,r[1:5])) for r in table('005',1)[1:]},'CounterFact table mismatch')
    require(zs=={r[0]:[int(r[i]) for i in (1,5,6)] for r in table('011',0)[1:]},'zsRE table mismatch')
    keep={}
    for v in 'FH':
        require(sorted(sum(lock['chains'],[]))==choices[v],'Sequence selection changed')
        keep[v]=[0,0,0,0]
        for j,ids in enumerate(lock['chains']):
            chain=get(f'chains/{j}_{v}.gz')
            final=chain['steps']['10']
            require(ids==chain['ids']==final['probes'],'Sequence order changed')
            for i,score in zip(ids,final['scores'],strict=True):
                before=rows[i]['before']
                isolated=outcome(before,rows[i][v]['after'])[0]
                end,_,lost=outcome(before,score)
                keep[v]=[x+y for x,y in zip(keep[v],(isolated,end,isolated*end,lost))]
    require(keep=={r[0]:[int(r[1]),int(r[3]),int(r[4].split('/')[0]),int(r[6])] for r in table('009',0)},'Retention mismatch')
    b=get('boolq.gz')
    require(sorted(b['ids'])==list(range(3270)) and len(b['gold'])==3270,'BoolQ coverage')
    acc={v:sum((p>=.5)==g for p,g in zip(pred,b['gold'],strict=True)) for v,pred in b['scores'].items()}
    require(acc==read(P/'boolean.done')['right'] and [acc[v] for v in ['base','A','E','F']]==[int(r[1]) for r in table('011',1)],'BoolQ mismatch')
    mm=read(P/'general/base.json')
    require(len(set(mm['ids']))==280 and sorted(mm['ids'])==sorted(protocol['mmlu']),'MMLU-Pro sample changed')
    base=[x==y for x,y in zip(mm['baseline'],mm['gold'],strict=True)]
    mm_table=table('011',2)
    require(mm_table[0][1]==f'{mean(base):.1%}','MMLU-Pro original')
    for v,row in zip(ARMS,mm_table[1:],strict=True):
        data=[]
        for i in choices[v]:
            if ds[i][v].get('general'):
                item=read(P/f'general/{v}_{i}.json')
                require(item['id']==rows[i]['id'],'MMLU-Pro patch ID')
                data.extend(x==y for x,y in zip(item['pred'],mm['gold'],strict=True))
        require(len(data)==840,'MMLU-Pro response count')
        require(row==[v,f'{mean(data):.1%}',str(sum(x and not y for x,y in zip(base*3,data))),
                      str(sum(y and not x for x,y in zip(base*3,data)))],'MMLU-Pro '+v)
    return (f"Verified 2,000 CounterFact outcomes, 500 selected zsRE edits across 100 subjects, 20 sequences, "
            f"3,270 BoolQ labels and 8,400 edited MMLU-Pro responses. "
            f"F had {cf['F'][1]} strict successes, {cf['F'][2]} harmful edits and {cf['F'][3]} nearby answers lost.")

@lru_cache(maxsize=1)
def snapshot(master_time,zip_time):
    book=read(MASTER)
    info=verify(book)
    scores=verify_scores(book)
    if any(r['milestone']==2 for r in book['metadata']['dwsp']['sections']):
        from milestone2_results import verify_section
        scores+=' '+verify_section(book)
    if any(r['milestone']==3 for r in book['metadata']['dwsp']['sections']):
        from milestone3_results import verify_section as verify_m3
        scores+=' '+verify_m3(book)
    if any(r['milestone']==4 for r in book['metadata']['dwsp']['sections']):
        from milestone4_results import verify_section as verify_m4
        scores+=' '+verify_m4(book)
    if any(r['milestone']==5 for r in book['metadata']['dwsp']['sections']):
        from milestone5_results import verify_section as verify_m5
        scores+=' '+verify_m5(book)
    if any(r['milestone']==6 for r in book['metadata']['dwsp']['sections']):
        from milestone6_results import verify_section as verify_m6
        scores+=' '+verify_m6(book)
    if any(r['id']=='performance-audit' for r in book['metadata']['dwsp']['sections']):
        from audit_results import verify_section as verify_audit
        scores+=' '+verify_audit(book)
    if any(r['id']=='thermal-audit' for r in book['metadata']['dwsp']['sections']):
        from thermal_results import verify_section as verify_thermal
        scores+=' '+verify_thermal(book)
    if any(r['milestone']==7 for r in book['metadata']['dwsp']['sections']):
        from milestone7_results import verify_section as verify_m7
        scores+=' '+verify_m7(book)
    if any(r['milestone']==8 for r in book['metadata']['dwsp']['sections']):
        from milestone8_results import verify_section as verify_m8
        scores+=' '+verify_m8(book)
    if any(r['milestone']==9 for r in book['metadata']['dwsp']['sections']):
        from milestone9_results import verify_section as verify_m9
        scores+=' '+verify_m9(book)
    info['outputs']=sum(len(c.get('outputs',[])) for c in book['cells'])
    info['original_pngs']=sum('image/png' in o.get('data',{}) for c in book['cells'] for o in c.get('outputs',[]))
    info['distinct_pngs']=len({digest(base64.b64decode(''.join(o['data']['image/png']))) for c in book['cells'] for o in c.get('outputs',[]) if 'image/png' in o.get('data',{})})
    info['code_cells']=sum(c['cell_type']=='code' for c in book['cells'])
    nb=nbformat.reads(json.dumps(book),as_version=4)
    return {c.id:c for c in nb.cells},info,scores

def checked():
    return snapshot(MASTER.stat().st_mtime_ns,BUNDLE.stat().st_mtime_ns)

def show(cell_id):
    """Display an archived output by stable ID. Never interpret historical source."""
    from IPython.display import display, Markdown
    cells,info,scores=checked()
    if cell_id=='check':
        display(Markdown(f"**Evidence verified** · {info['original_files']} files · {info['outputs']} saved outputs · {info['original_pngs']} graphs\n\n"+scores))
        return
    c=cells[cell_id]
    for o in c.outputs:
        if o.output_type=='stream':
            print(o.text,end='')
        elif o.output_type=='error':
            print('Archived exception from the interrupted run\n'+'\n'.join(o.traceback))
        else:
            display(o.data,raw=True,metadata=o.get('metadata',{}))

def view():
    """Create the ephemeral review from a verified snapshot and fixed calls only."""
    from copy import deepcopy
    cells,_,_=checked()
    out=[]
    def command(key):
        c=nbformat.v4.new_code_cell("from dwsp_review import show\nshow("+repr(key)+")")
        c.id='review-'+str(len(out))
        c.metadata.update(editable=False,deletable=False,jupyter={'source_hidden':True})
        return c
    intro=nbformat.v4.new_markdown_cell(
        "# DWSP · Review mode\n\n**Run All** verifies the recorded results and displays saved outputs in memory. "
        "Training and inference are disabled in this view. The original failure is shown as a historical log. "
        "Open **Original code** to inspect each experiment. Changes to this view are temporary.\n\n"
        "[Milestone 8](#m8-index) · [Milestone 7](#m7-index) · [Thermal efficiency](#thermal-audit) · [Performance audit](#performance-audit) · [Milestone 6](#m6-index) · [Milestone 5](#m5-index) · [Milestone 4](#m4-index) · [Milestone 3](#m3-index) · [Milestone 2](#m2-index) · [Download the 32 original Milestone 1 notebooks](archive/milestone_01.zip)")
    intro.id='review-guide'
    out.extend([intro,command('check')])
    for c in cells.values():
        if c.cell_type=='markdown':
            a=deepcopy(c)
            a.source=re.sub(r'\]\((?:archive/milestone_01/|runs/)[^()\n]+\.ipynb\)','](archive/milestone_01.zip)',a.source)
            if a.id=='dwsp-index':
                a.source=a.source.split('> **Reading the record**')[0]
            out.append(a)
        elif c.cell_type=='code':
            original=nbformat.v4.new_markdown_cell(
                '<details><summary>Original code · '+html.escape(c.id)+'</summary><pre><code>'+
                html.escape(c.source)+'</code></pre></details>')
            original.id='source-'+str(len(out))
            a=command(c.id)
            a.outputs=deepcopy(c.outputs)
            if c.metadata.get('jupyter',{}).get('outputs_hidden'):
                a.metadata.jupyter.outputs_hidden=True
            out.extend([original,a])
        else:
            out.append(deepcopy(c))
    nb=nbformat.v4.new_notebook(cells=out,metadata=dict(kernelspec=dict(
        name='python3',display_name='Python 3',language='python')))
    nbformat.validate(nb)
    return nb

def lab():
    os.chdir(ROOT)
    checked()
    os.environ.setdefault('JUPYTER_DATA_DIR',str(ROOT/'.cache'/'review-jupyter'))
    from jupyter_server.serverapp import ServerApp
    from jupyter_server.services.contents.filemanager import FileContentsManager
    from tornado.web import HTTPError
    from traitlets.config import Config
    class ReviewManager(FileContentsManager):
        def _notebook_model(self,path,content=True,require_hash=False):
            if path.strip('/')!=MASTER.name:
                raise HTTPError(403,'Only the master is available in review mode')
            model=super()._notebook_model(path,content=False,require_hash=require_hash)
            model['writable']=False
            if content:
                model.update(content=view(),format='json')
            return model
        def save(self,model,path=''):
            raise HTTPError(403,'Review mode leaves files unchanged')
        def delete_file(self,path):
            raise HTTPError(403,'Review mode leaves files unchanged')
        def rename_file(self,old_path,new_path):
            raise HTTPError(403,'Review mode leaves files unchanged')
    config=Config()
    config.ServerApp.contents_manager_class=ReviewManager
    config.ServerApp.root_dir=str(ROOT)
    config.ServerApp.open_browser=False
    config.ServerApp.ip='127.0.0.1'
    config.ServerApp.allow_remote_access=False
    config.ServerApp.terminals_enabled=False
    config.ServerApp.default_url='/lab/tree/'+MASTER.name
    config.ServerApp.jpserver_extensions={'jupyterlab': True}
    config.LabApp.extension_manager='readonly'
    app=ServerApp.instance(config=config)
    app.initialize(argv=[],find_extensions=False)
    require(isinstance(app.contents_manager,ReviewManager),'Unsafe contents manager. Refusing to serve.')
    require(not app.open_browser and app.ip=='127.0.0.1','Local review settings missing')
    app.start()

def test():
    from nbclient import NotebookClient
    nb=view()
    require(all(c.source.startswith("from dwsp_review import show\nshow(") for c in nb.cells if c.cell_type=='code'),'Unexpected command')
    # The test never passes the historical notebook to a Python kernel.
    run=NotebookClient(nb,timeout=90,kernel_name='python3',allow_errors=False)
    run.execute(cwd=str(ROOT))
    images=lambda cells:[digest(base64.b64decode(o.data['image/png'])) for c in cells for o in c.get('outputs',[]) if 'image/png' in o.get('data',{})]
    got=images(nb.cells)
    require(got==images(checked()[0].values()),'Review image mismatch')
    require('Evidence verified' in str(nb.cells[1].outputs),'Missing verification result')
    print('Review Run All passed.',len(got),'unchanged PNGs. No notebook was saved.')

if __name__=='__main__':
    os.chdir(ROOT)
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
        OPENBLAS_NUM_THREADS='1',IPYTHONDIR=str(ROOT/'.cache/ipython'))
    if sys.argv[1:]==['--lab']:
        lab()
    elif sys.argv[1:] in ([],['--test']):
        _,info,summary=checked()
        print(info)
        print(summary)
        if '--test' in sys.argv:
            test()
    else:
        raise SystemExit('Options: --test or --lab')

