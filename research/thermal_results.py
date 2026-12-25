"""Offline verification and original figures for the thermal methods addendum."""
import json,hashlib,base64,io,gzip,statistics as st
from pathlib import Path
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
P=ROOT/'runs/thermal_audit'
SPEC=ROOT/'runs/milestone6/protocol.json'
prior='0ee60c7ec617cc49d98adab7e3a75896e1a8222177a16599e707b6ca2930336f'
title='Thermal efficiency on the laptop GPU'
labels=dict(A='Reference',B='95% pace',C='90% pace',D='80% pace',E='Adaptive',F='Adaptive + short')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def manifest():
    paths=[*P.glob('*.json.gz'),P/'interrupted.json',ROOT/'thermal_train_guard.py',ROOT/'thermal_train.py',SPEC,ROOT/'thermal_results.py',ROOT/'thermal_worker.py',ROOT/'thermal_guard.py',
           ROOT/'audit_scoring.py',ROOT/'audit_training.py',ROOT/'performance_audit.py',ROOT/'dwsp_locality_mmlu.py']
    return {str(f.relative_to(ROOT)):sha(f) for f in sorted(paths)}

@lru_cache(None)
def data(stage):
    def fetch(name):
        with gzip.open(P/(name+'.json.gz'),'rt') as f:r=json.load(f)
        assert r['stage']==name and r['exit']==0 and not r['error']
        assert r['peak']<=79 and r['swap']==0 and r['ram']<=5*2**30 and r['writes']<=2**20
        assert r['free_mib'][0]>=7900 and r['free_mib'][1]>=4800
        assert all(sha(ROOT/f)==h for f,h in r['source'].items())
        return r
    if stage in ('train','retest'):
        parts=[fetch(stage+str(i)) for i in range(2)]
        assert all(d['allocator']=='garbage_collection_threshold:0.55' for d in parts)
        assert parts[0]['extra']==parts[1]['extra']
        d=dict(parts[0],stage=stage)
        for key in ['seconds','writes','samples','stops','records']:d[key]=parts[0][key]+parts[1][key]
        for key in ['ram','peak']:d[key]=max(z[key] for z in parts)
        assert all(r['oom']==0 for r in d['records'])
    else:d=fetch(stage)
    spec=json.loads(SPEC.read_text())
    assert d['stage']==stage and d['exit']==0 and d['error'] is None
    assert d['peak']<=79 and d['swap']==0 and d['ram']<=5*2**30 and d['writes']<=2**20
    assert d['free_mib'][0]>=7900 and d['free_mib'][1]>=4800
    assert all(sha(ROOT/f)==h for f,h in d['source'].items())
    assert all(s[1]<=d['peak'] for s in d['samples'])
    assert all(a[0]<b[0] for a,b in zip(d['samples'],d['samples'][1:]))
    seqs=['AF'] if stage=='pilot' else ['ACFEDB','BDEFCA']
    if stage in ('verify','retest'):
        arm=d['extra'][0]
        seqs=['A'+arm,arm+'A']
    assert len(d['records'])==sum(map(len,seqs))
    for n,seq in enumerate(seqs):
        rs=[r for r in d['records'] if r['n']==n]
        assert ''.join(r['arm'] for r in rs)==seq
        assert len({r['digest'] for r in rs})==1
        for r in rs:
            assert r['initial']<=69 and r['start']<r['end']<=r['reset'] and len(points(d,r))>=2
        if stage in ('train','retest'):
            assert all(r['checks']==rs[0]['checks'] and digest(r['checks'])==r['digest'] for r in rs)
            assert all(r['seed']==[2101,2111,2107,2117][n+2*(stage=='retest')] for r in rs)
            for r in rs:
                assert r['units']==len(r['checks'])*44==(264 if stage=='retest' else 132)
                assert all(len(loss)==44 and len(h)==64 for _,_,h,loss in r['checks'])
        else:
            i=(1 if stage=='pilot' else 12 if stage=='qwen' else 14)+n
            count=4 if stage=='pilot' else 14
            offset=0 if stage=='pilot' else (i-12)*14
            for r in rs:
                assert r['idx']==i and r['subject']==spec['train'][i] and r['restored']
                assert r['edits']==dict(pilot=3,qwen=32,verify=64)[stage]
                assert sorted(r['mmlu'])==sorted(spec['mmlu'][offset:offset+count])
                assert len(r['pred'])==2 and all(len(q)==count for q in r['pred'])
                assert all(r[k]==rs[0][k] for k in ['shapes','mmlu','graph','margins','changes','pred'])
    return d

def points(d,r,reset=False):
    return [s for s in d['samples'] if r['start']<=s[0]<=r['reset' if reset else 'end']]
def cycle(r):return r['reset']-r['start']
def stats(stage,k):
    d=data(stage)
    rows=[r for r in d['records'] if r['arm']==k]
    assert len(rows)==2
    dots=[s for r in rows for s in points(d,r)]
    secs=sum(cycle(r) for r in rows)
    dur=sum(r['end']-r['start'] for r in rows)
    pause=[max(0,min(y,r['end'])-max(x,r['start'])) for r in rows for x,y in d['stops']]
    return dict(rows=rows,total=secs,work=dur,rest=secs-dur,peak=max(s[1] for s in dots),
                pace=sum(r['delay'] for r in rows),stops=sum(x>0 for x in pause),held=sum(pause),
                speed=sum(r.get('edits',r['units']) for r in rows)*60/secs,
                hot=100*sum(s[1]>75 for s in dots)/len(dots),temp=st.mean(s[1] for s in dots),
                util=st.mean(s[2] for s in dots if s[2]!=None))
def pick(stage):
    # E and F use identical pacing for training. Treat them as repeats.
    keys='BCDEF' if stage=='qwen' else 'BCDE'
    def cost(k):
        value=stats(stage,k)['total']
        if k=='E' and stage=='train':value=(value+stats(stage,'F')['total'])/2
        return value
    return min(keys,key=cost)
def compare(stage):
    key=pick('qwen' if stage=='verify' else 'train')
    assert data(stage)['extra']==[key]
    a,b=[stats(stage,k) for k in ('A',key)]
    ratios=[1-cycle(y)/cycle(x) for x,y in zip(a['rows'],b['rows'])]
    win=min(ratios)>.05 and b['stops']<=a['stops'] and b['hot']<=a['hot']
    return key,a,b,ratios,win

def comparison_text(stage):
    k,a,b,ratios,win=compare(stage)
    task='Qwen' if stage=='verify' else 'd1'
    diff=100*(1-b['total']/a['total'])
    change=f'{abs(diff):.1f}% '+('less time' if diff>0 else 'more time')
    conclusion='The candidate met the audit threshold.' if win else 'Keep the reference schedule for now.'
    return (f"**{task} confirmation.** {k} ({labels[k]}) took {change} overall, including recovery. "
            f"Time saved in the two comparisons was {ratios[0]*100:+.1f}% and {ratios[1]*100:+.1f}%. "
            f"Guard pauses accounted for {a['held']:.1f} s with A and {b['held']:.1f} s with {k}. "
            f"Work samples above 75°C changed from {a['hot']:.1f}% to {b['hot']:.1f}%. {conclusion}")
def introduction():
    return comparison_text('verify')+'\n\n'+comparison_text('retest')+"""

**Interpretation.** Qwen completed both longer trials sooner. Its share of work samples above 75°C rose slightly. This small difference does not establish that either schedule runs cooler. The combined schedule changes both the scorer and the pacing. In screening, adaptive pacing alone took longer than A. The results do not isolate a speed benefit from adaptive pacing.

**Question.** Can the same hardware complete the same work sooner while spending less time hot? Each trial starts at or below 69°C. The primary measure includes work, pacing, any enforced stops and the wait to return to 68°C or below. Model loading, data preparation between rounds and initial warmup are excluded. The first trial can start cooler. The second round reverses the run order.

**Schedules.** A runs at normal speed until the shared slowdown. B, C and D add short waits after units of work to target 95%, 90% and 80% active time. The percentages describe pacing. The GPU power settings stay unchanged. E starts easing off above 70°C. F uses the same adaptive pacing with the previously tested short CounterFact scorer. For training, F repeats E because Qwen is unloaded. All schedules reduce work at 73°C. A separate guard suspends the worker at 78°C to leave a margin below 79°C and resumes at 69°C. A sensor error aborts the job.

**Selection.** We ranked the alternatives by total time across the two screening rounds, averaging E and F for training. The fastest alternative in each workload faced A in two longer rounds, with the order reversed. The audit uses a practical threshold of over 5% time saved in each round, no extra enforced stops and no increase in the fraction of work samples above 75°C. This descriptive test cannot predict whole-milestone runtime or long-term hardware wear. A is a protected reference. The previous unrestricted schedule was excluded so that every trial would start slowing at 73°C."""
def table(stage):
    q=stage in ('qwen','verify')
    unit='Edits/min' if q else 'Steps/min'
    s=['| Strategy | Work s | Recovery s | Total s | '+unit+' | GPU °C mean / peak | Above 75°C | GPU use | Stops |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in sorted({r['arm'] for r in data(stage)['records']}):
        r=stats(stage,k)
        s.append(f"| {k} · {labels[k]} | {r['work']:.1f} | {r['rest']:.1f} | {r['total']:.1f} | {r['speed']:.1f} | {r['temp']:.1f} / {r['peak']} | {r['hot']:.1f}% | {r['util']:.0f}% | {r['stops']} |")
    if not q:s=[row.replace('F · Adaptive + short','F · Adaptive repeat') for row in s]
    return '\n'.join(s)

def evidence():
    stages=['pilot','qwen','train','verify','retest']
    docs=list(map(data,stages))
    maxram=max(d['ram'] for d in docs)/2**30
    maxgpu=max(r['peak'] for d in docs for r in d['records'])
    maxt=max(d['peak'] for d in docs)
    dt=sum(d['seconds'] for d in docs)
    held=sum(y-x for d in docs for x,y in d['stops'])
    writes=sum(d['writes'] for d in docs)
    nstops=sum(len(d['stops']) for d in docs)
    refs=lambda s:[r for r in data(s)['records'] if r['arm']!='A']
    q=refs('qwen')+refs('verify')
    u=refs('train')+refs('retest')
    m=sum(18*(1+r['edits']) for r in q)
    c=sum(r['edits'] for r in q)
    preds=sum(2*len(r['mmlu']) for r in q)
    params=sum(len(r['checks']) for r in u)
    levels=[r['initial'] for d in docs[1:] for r in d['records']]
    links=' · '.join(f'[{f.name.split(".")[0]}]({f.relative_to(ROOT)})' for f in sorted(P.glob('*.json.gz')))
    retries=sum(r['retries'] for stage in ('train','retest') for r in data(stage)['records'])
    reserved=max(r['reserved'] for stage in ('train','retest') for r in data(stage)['records'])
    assert json.loads((P/'interrupted.json').read_text())['commandExit']==143
    return f"""**Equivalence.** Against each round’s reference, Qwen matched {m:,} margins across {c:,} paired edits plus baselines, {preds:,} MMLU-Pro choices and {len(q)} graph and activation checksums. All rollback checks passed. The deterministic training pairs matched {44*params:,} losses and {params} final parameter hashes. Counts include repeated comparisons on shared inputs and exclude the pilot. The compact receipts retain score and weight-change hashes, individual answer choices, training losses and final parameter hashes.

**Resource record.** The seven completed jobs took {dt/60:.1f} minutes including startup and warmup, excluding the interrupted attempt. Measured trials started between {min(levels)} and {max(levels)}°C. The highest guard reading was {maxt}°C. There were {nstops} enforced stops lasting {held:.1f} seconds in total. Peak job RAM was {maxram:.2f} GiB under a 5 GiB cap with swap disabled. Peak PyTorch allocation was {maxgpu:,} MiB. The sampled worker write counter reached {writes:,} bytes summed across jobs, excluding the receipts and publication. Sensor readings are sampled, so brief excursions can be missed. The GPU reported 312 W while idle against a reported 60 W limit. Power samples are retained for inspection. Energy comparisons are omitted.

**Interrupted attempt.** The original training session received a termination signal after 11 of 12 trials printed results. It also reported temporary CUDA allocation failures. The cause of termination is unknown. Its unsaved measurements are excluded. Both screening rounds were rerun as separate jobs with three fits per strategy, earlier cache reclamation and release of unused CUDA allocations between fits. Both longer rounds kept these memory controls. The completed training trials recorded {retries} allocator retries, zero out-of-memory errors and at most {reserved:,} MiB reserved by PyTorch. The same settings apply to the reference and candidate in each comparison.

**Scope.** The RTX 3050 Laptop GPU ran Qwen3.5-2B and d1-Omni head training separately. Each Qwen round extracted activations, down-projection group similarities and intervention effects, then compared 18 CounterFact margins per score and checked 14 MMLU-Pro questions before and after an edit. The questions came from the recorded Milestone 6 evaluation. The four CounterFact requests came from the training split. Their padded prompt widths were 22–31 tokens. The reproducible edit controls test execution speed and consistency, with no new model-quality claim. The d1 rounds used M, E and G on saved training traces with matched deterministic seeds. Each longer training round uses six fits instead of three, with fresh seeds relative to screening. These are short trials. Run order, initial heat and background activity can influence their results.

**Receipts** · {links} · [Interrupted attempt](runs/thermal_audit/interrupted.json)

[Monitor](thermal_guard.py) · [Qwen workloads](thermal_worker.py) · [Training monitor](thermal_train_guard.py) · [Training](thermal_train.py) · [Checks and plots](thermal_results.py) · [Benchmark IDs](runs/milestone6/protocol.json)"""

def figure(which):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ink,teal,cool,orange='#193651','#007c74','#9cc8d9','#c3521c'
    f=Figure(figsize=(11.7,5.15 if which==0 else 6.8),dpi=122,facecolor='white')
    FigureCanvasAgg(f)
    def style(ax):
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=ink,length=0,pad=5,labelsize=9)
        ax.set_axisbelow(True)
    if which==0:
        f.text(.045,.91,'Time to finish both screening rounds',fontsize=17,color=ink,weight='bold')
        f.text(.045,.846,'Shorter bars mean less waiting for the next job. Both rounds use the same schedules in reverse order.',fontsize=10.5,color=ink)
        for i,stage in enumerate(['qwen','train']):
            ax=f.add_axes([.182+.397*i,.18,.353,.54])
            style(ax)
            ax.grid(axis='x',color='#e1e8ec')
            x=[stats(stage,k) for k in labels]
            ax.barh(range(6),[r['work'] for r in x],height=.59,color=teal)
            ax.barh(range(6),[r['rest'] for r in x],left=[r['work'] for r in x],height=.59,color=cool)
            edge=max(v['total'] for v in x)
            ax.set_xlim(0,edge*1.19)
            ax.set_yticks(range(6),[k+('   '+labels[k] if i==0 else '') for k in labels])
            ax.invert_yaxis()
            for j,r in enumerate(x):ax.text(r['total']+edge*.02,j,f"{r['total']:.1f}",color=ink,va='center',fontsize=9)
            ax.set_title(['Qwen  ·  64 edits + graph and benchmark checks','d1-Omni  ·  264 training steps'][i],fontsize=10.25,weight='bold',color=ink,pad=12)
        f.legend(handles=[Patch(color=teal,label='Work including pacing'),Patch(color=cool,label='Recovery to 68°C or below')],loc='lower center',bbox_to_anchor=(.5,.025),frameon=False,ncol=2,title='Seconds')
    else:
        f.text(.05,.93,'Temperature during the longer comparisons',fontsize=17,color=ink,weight='bold')
        f.text(.05,.882,'Each line starts when work begins. Dots mark work completion. The remaining time is recovery.',fontsize=10.5,color=ink)
        for i,stage in enumerate(['verify','retest']):
            k,a,b,ratio,win=compare(stage)
            d=data(stage)
            for j in range(2):
                ax=f.add_axes([.092+.47*j,.56-i*.385,.394,.224])
                style(ax)
                ax.axhspan(65,75,color='#e7f5ef')
                ax.axhline(78,ls=':',color=orange,lw=1.5)
                ax.grid(axis='y',color='#dae2eb')
                for group,color in [(a,ink),(b,teal)]:
                    r=group['rows'][j]
                    samples=points(d,r,True)
                    xs=[s[0]-r['start'] for s in samples]
                    ax.plot(xs,[s[1] for s in samples],color=color,lw=1.65,label=r['arm']+' · '+labels[r['arm']])
                    ax.scatter(r['end']-r['start'],r['final'],s=23,color=color,zorder=4)
                ax.set_xlim(left=0)
                ax.set_ylim(min(59,min(r['initial'] for r in d['records'])-3),80)
                if not j:ax.set_ylabel('GPU temperature (°C)',fontsize=9,color=ink)
                if i:ax.set_xlabel('Elapsed seconds',fontsize=9,color=ink)
                order=' → '.join(r['arm'] for r in d['records'] if r['n']==j)
                ax.set_title(('Qwen' if i==0 else 'd1-Omni')+f'   ·   Round {j+1}   ·   {order}',color=ink,fontsize=11,weight='bold',pad=8)
                ax.legend(fontsize=8.5,loc='lower center',bbox_to_anchor=(.5,-.025),ncol=2,framealpha=.9,edgecolor='none')
        f.legend(handles=[Patch(color='#e7f5ef',label='Preferred 65–75°C'),Line2D([0],[0],color=orange,linestyle=':',label='Early pause at 78°C')],loc='lower center',bbox_to_anchor=(.5,.025),frameon=False,ncol=2)
    out=io.BytesIO();f.savefig(out,format='png')
    return base64.b64encode(out.getvalue()).decode('ascii')
def textblock(i):
    if i==0:return introduction()+'\n\n### Screening · Qwen\n\n'+table('qwen')+'\n\n### Screening · d1-Omni\n\n'+table('train')+'\n\nRates include recovery and all trial tasks. Temperatures, utilization and the share above 75°C use work samples only. The guard checks more frequently than the saved trace. Work includes enforced pauses. Recovery measures additional cooling after work ends.'
    return '### Longer trials · Qwen\n\n'+table('verify')+'\n\n### Longer trials · d1-Omni\n\n'+table('retest')+'\n\n'+evidence()

def outputs(i):return [{'text/markdown':textblock(i)},{'image/png':figure(i)}]
def present(i):
    from IPython.display import display
    for d in outputs(i):display(d,raw=True)
def make_cells():
    from nbformat.v4 import new_output,new_code_cell
    return [new_code_cell(f"from thermal_results import present\npresent({i})",execution_count=i+1,
             outputs=[new_output('display_data',data=d) for d in outputs(i)],
             metadata=dict(dwsp_thermal=i,dwsp_inputs=manifest())) for i in (0,1)]
def verify_section(book):
    cells=[c for c in book['cells'] if 'dwsp_thermal' in c['metadata']]
    assert len(cells)==2
    for i,c in enumerate(cells):
        assert c['metadata']['dwsp_inputs']==manifest() and c['metadata']['dwsp_thermal']==i
        assert ''.join(c['outputs'][0]['data']['text/markdown'])==textblock(i)
    return 'Thermal audit verified six schedules and two longer paired rounds per workload.'
