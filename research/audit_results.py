"""Reproduce the performance appendix from the local audit receipts, without CUDA."""
from pathlib import Path
import json, hashlib, io, base64
ROOT = Path(__file__).resolve().parent
P = ROOT / 'runs/performance_audit'
M = ROOT / 'runs/milestone6'
title = 'Performance audit before Milestone 7'
oldsha='b2ea67f0fe48b691963042a061d3139f35c8256b022729a12048e7301746d64f'

def manifest():
    paths = [ROOT/f for f in ('audit_guard.py','audit_scoring.py','audit_training.py','performance_audit.py','audit_results.py')]
    paths += list(P.glob('*.json')) + [M/f for f in ('protocol.json','monitor.jsonl','interruption.json','interruption_mmlu.json')]
    return {str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(paths)}

def read(f):return json.loads(f.read_bytes())

def historical():
    log = [json.loads(s) for s in (M/'monitor.jsonl').read_text().splitlines()]
    durations={r['end']:r['seconds'] for r in log if 'end' in r}
    for f in ('interruption.json','interruption_mmlu.json'):
        r=read(M/f)
        durations[r['start']['start']]+=r['observed_exit']-r['start']['time']
    fit=sum(x for k,x in durations.items() if k.startswith('fit6'))
    samples=[r for r in log if r.get('stage','').startswith('fit6')]
    return sum(durations.values()),fit,durations['evaluate6'],sum(r['paused'] for r in samples),len(samples)

def measurements():
    receipts=[read(f) for f in sorted(P.glob('*.json'))]
    assert len([d for d in receipts if d['exit']])==2
    assert all(d['ram_peak']<=5*2**30 and d['swap']==0 and d['max_c']<=79 and d['worker_writes']==0 for d in receipts)
    assert all(d['started_free_mib'][0]>=7900 and d['started_free_mib'][1]>=4800 for d in receipts)
    spec=read(M/'protocol.json')
    totals={}; paired=[]; peaks=[]; widths=[]
    for key in ('score','confirm','train','traincheck'):
        d=read(P/(key+'.json'))
        assert d['stage']==key and not d['exit']
        rs=d['result']['results']
        assert len(rs)==6
        def active(a,b):
            return b-a-sum(max(0,min(b,j)-max(a,i)) for i,j in d['pauses'])
        if key.startswith('train'):
            assert {(r['original']['arm'],r['original']['group']) for r in rs}==set(zip('MGEMEG',[1,0,2,0,1,2]))
            for r in rs:
                a,b=r['original'],r['replay']
                assert a['seed']==b['seed']==(2101 if key=='train' else 2111)
                assert a['group']==b['group'] and a['arm']==b['arm'] and a['params']==b['params']
                assert a['loss']==b['loss'] and len(a['loss'])==44 and a['digest']==b['digest']
                assert r['max_loss_delta']==r['different_params']==r['max_param_delta']==0
            sets={k:[r[k] for r in rs] for k in ['original','replay']}
        else:
            sets={k:[] for k in (['original','short','graph'] if key=='score' else ['original','short'])}
            for i,r in enumerate(rs,0 if key=='score' else 6):
                assert i==r['index'] and r['id']==spec['train'][i]
                widths.extend(t[1] for t in r['shapes'])
                assert {z['mode'] for z in r['rows']}==set(sets)
                assert len(set(z['digest'] for z in r['rows']))==1
                for z in r['rows']:
                    assert z['margins']==738 and z['restored'] and len(z['steps'])==40
                    assert not any(z[k] for k in ('max_diff','unequal','outcome_changes','sign_flips'))
                    sets[z['mode']].append(z)
            paired.extend([[active(*z['span']) for z in pair] for pair in zip(sets['original'],sets['short'])])
        for mode,rows in sets.items():
            peaks.extend(r['peak'] for r in rows)
            totals[key,mode]=(sum(active(*r['span']) for r in rows),sum(r['span'][1]-r['span'][0] for r in rows))
    return totals,paired,widths,max(peaks),max(r['ram_peak'] for r in receipts)/2**30

def summary():
    t,p,w,gpu,ram=measurements()
    total,fit,test,stopped,n=historical()
    a,b=map(sum,zip(*p))
    screen,confirm=[read(P/f)['paused'] for f in ('score.json','confirm.json')]
    lines=[]
    for key,label,mode in [('score','Screen · short','short'),('score','Screen · short + replay','graph'),('confirm','Confirmation · short','short'),('train','Training · 2101','replay'),('traincheck','Training · 2111','replay')]:
        x,y=t[key,'original'];u,v=t[key,mode]
        lines.append(f'| {label} | {x:.2f} → {u:.2f} | {100*(1-u/x):.1f}% | {y:.2f} → {v:.2f} |')
    rt=sum(t[k,'original'][0] for k in ('train','traincheck'))
    ft=sum(t[k,'replay'][0] for k in ('train','traincheck'))
    links=' · '.join(f'[{f.stem}]({f.relative_to(ROOT)})' for f in sorted(P.glob('*.json')))
    return f"""**Qwen scoring.** The short path saved {100*(1-b/a):.1f}% of active time across 12 CounterFact panels ({a:.1f} → {b:.1f} seconds). It was faster in {sum(y<x for x,y in p)}/12 pairs. All 8,856 answer margins, edit summaries and 480 outcome classifications matched exactly. Every baseline returned after rollback.

| Comparison | Active seconds, reference → candidate | Active time saved | Elapsed seconds, including cooling |
|---|---:|---:|---:|
{chr(10).join(lines)}

**What was timed.** The first six training subjects screened three paths in balanced order. The next six used alternating order to confirm the short path. Each panel includes setup, baseline, 40 temporary edits, scoring and rollback verification. Each score includes the original prompt, a paraphrase, eight neighbors and eight CounterFact+ prompts. The edits are reproducible test controls on real Qwen weights. This measures runtime and equivalence only. It gives no new estimate of d1 accuracy. Loading and shared feature extraction are excluded. Active time subtracts recorded guard pauses. Cooling can fall unevenly across methods. Across all paths the guard paused the screening job for {screen:.1f} seconds and the confirmation job for {confirm:.1f} seconds. CUDA replay added setup cost and gave no additional active-time saving on the six screening panels.

**Training.** For d1 variants E, G and M we compared six paired runs per seed on training traces. Each pair included four warmup steps and 40 timed steps including replay setup. All 528 loss pairs and 12 final parameter hashes matched. Replay saved {100*(1-ft/rt):.1f}% ({rt:.2f} → {ft:.2f} seconds). An initial capture failed on CPU indices. A second attempt failed the warmup match. For M on batch type 1, that attempt also showed 204,470 differing parameters with a maximum absolute difference of 0.00003073. These two failures were observed on the console. Their receipts record only the exit status and resources. The completed pairs use GPU indices for replay and deterministic operations on both sides. This comparison covers three batch types and does not establish equivalence to historical training. Keep the existing training procedure.

**What this could save.** Milestone 6 logged about {total/60:.0f} minutes including interrupted work. Its three fitting stages took {fit/60:.0f} minutes including feedback, proposals and retention checks. The guard recorded a paused worker in {stopped} of {n} periodic fitting samples. The samples cannot give exact cooling time. CounterFact and zsRE evaluation together took {test/60:.0f} minutes. At the measured average saving of {(a-b)/12:.2f} seconds per panel, 400 comparable CounterFact panels would save about {(a-b)/12*400/60:.0f} active minutes. This projection excludes extra controls, cooling, other tasks and future verification overhead.

**Use limits.** Tested prompt widths were {min(w)}–{max(w)} tokens. The candidate reuses attention masks and skips unused state calculations on one short, stateless chunk. Keep it opt-in for the tested implementation (Qwen module SHA-256 `aac2a1bcca88829afc6dbdf83f97155ebf64d800ee9d703af3802a9aebcfcd18`). Before expanding coverage, compare baseline, edited and restored scores with the original implementation on new batch shapes. Fall back on any mismatch. Keep all seeds, control edits and benchmarks.

**Resources.** RTX 3050 Laptop, PyTorch 2.14.1+cu130. Peak job RAM {ram:.2f} GiB under 5 GiB with job swap disabled. Maximum sampled GPU temperature 79 °C, with resume at 69 °C. Peak PyTorch allocation in measured comparisons {gpu:,} MiB. Sampled worker disk writes were zero. The pilot and both failed attempts are excluded from timings.

**Run evidence** · {links}

[Guard](audit_guard.py) · [Experiment](performance_audit.py) · [Scoring](audit_scoring.py) · [Training](audit_training.py) · [Verification](audit_results.py) · [Milestone 6 log](runs/milestone6/monitor.jsonl)"""

def chart():
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    t,p,_,_,_=measurements()
    f=Figure(figsize=(11,4.65),dpi=130,facecolor='white')
    FigureCanvasAgg(f)
    ax=f.add_axes([.08,.19,.51,.58])
    ink='#172f48'; teal='#097b71'
    f.text(.055,.9,'Qwen scoring time for 40 temporary edits per subject',size=17,weight='bold',color=ink)
    f.text(.055,.82,'Seconds per CounterFact panel, including setup and rollback checks',size=11,color='#47617c')
    ax.set_ylim(0,max(max(z) for z in p)*1.18)
    ax.set_xlim(.5,12.5)
    ax.set_xticks(range(1,13))
    ax.set_xlabel('Screening (1–6)                 Confirmation (7–12)',labelpad=8,color=ink)
    ax.axvline(6.5,ls=':',color='#92a2b2')
    ax.grid(axis='y',color='#e2e8ee')
    ax.set_axisbelow(True)
    for j,col in enumerate([ink,teal]):
        ax.bar([i+1+(j-.5)*.39 for i in range(12)],[r[j] for r in p],width=.36,color=col,label=['Original','Short path'][j])
    ax.legend(frameon=False,ncol=2,loc='upper center',fontsize=9)
    ax.set_ylabel('Active seconds',color=ink)
    bx=f.add_axes([.69,.19,.28,.58])
    values=[[sum(t[k,m][i] for k in ('score','confirm')) for m in ('original','short')] for i in range(2)]
    for j,col in enumerate([ink,teal]):
        bars=bx.bar([i+(j-.5)*.37 for i in [0,1]],[r[j] for r in values],width=.34,color=col)
        bx.bar_label(bars,fmt='%.1f',padding=3,fontsize=10,color=col)
    bx.set_ylim(0,max(max(z) for z in values)*1.22)
    bx.set_xticks([0,1],['Active','With cooling'])
    bx.set_ylabel('Total seconds across 12 panels',color=ink)
    bx.grid(axis='y',color='#e2e8ee')
    bx.set_axisbelow(True)
    for a in (ax,bx):
        a.spines[:].set_visible(False)
        a.tick_params(colors=ink,length=0,pad=5)
    f.text(.055,.025,'Pauses depend on the order and starting temperature. The total bars exclude loading and shared trace collection.',color='#47617c',size=9.5)
    out=io.BytesIO()
    f.savefig(out,format='png')
    return base64.b64encode(out.getvalue()).decode()

def outputs():
    return [{'text/markdown':summary()},{'image/png':chart()}]

def present():
    from IPython.display import display
    for out in outputs():display(out,raw=True)

def make_cells():
    from nbformat.v4 import new_code_cell,new_output
    return [new_code_cell('from audit_results import present\npresent()',execution_count=1,
        outputs=[new_output('display_data',data=d) for d in outputs()],
        metadata={'dwsp_audit':'performance-audit','dwsp_inputs':manifest()})]

def verify_section(book):
    cell,=[c for c in book['cells'] if c['metadata'].get('dwsp_audit')=='performance-audit']
    assert cell['metadata']['dwsp_inputs']==manifest()
    assert ''.join(cell['outputs'][0]['data']['text/markdown'])==summary()
    return 'Performance audit verified 8,856 margins and 12 parameter hashes.'
