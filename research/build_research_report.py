"""Build the offline DWSP research report from saved notebooks. No model imports.
Run .venv/bin/python -B build_research_report.py [--check].
To extend, add a PHASES entry, the notebook mapping if shared, figure titles,
evidence paths, and matching output checks. Update the executive text explicitly.
"""
from pathlib import Path
import base64, json, hashlib, html, re, sys, os, collections
from urllib.parse import quote,unquote
import mistune

os.chdir(Path(__file__).resolve().parent)
REPORT=Path('DWSP_research_report.html')
R=Path('runs')
md=mistune.create_markdown(escape=True,plugins=['table'])
esc=html.escape
from zipfile import ZipFile
BUNDLE=Path('archive/milestone_01.zip')
with ZipFile(BUNDLE) as packed:
    archive_files={Path(name) for name in packed.namelist()}
    recorded=json.loads(Path('DWSP_master.ipynb').read_bytes())['metadata']['dwsp']['source_files']
    assert sorted(recorded)==sorted(packed.namelist())
    archive_books={}
    for filename,expected in recorded.items():
        raw=packed.read(filename)
        if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError(filename)
        archive_books[Path(filename)]=json.loads(raw)
def read(p):
    path=Path(p)
    if path in archive_books:return archive_books[path]
    return json.loads(path.read_text())
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def link(p,label=None):
    p=Path(p)
    if p in archive_files:
        label=(label or p.name)+' (ZIP)'
        p=BUNDLE
    if not p.exists():raise FileNotFoundError(p)
    return f'<a href="{quote(str(p))}" target="_blank" rel="noopener">{esc(label or p.name)}</a>'
def table(t):return '<div class="scroll">'+md(t.strip())+'</div>'
def fold(title,body):return '<details><summary>'+title+'</summary>'+body+'</details>'
def notes(s):return md(s.replace('§',chr(96)))
def jsontext(d):return json.dumps(d,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')

# The first two fields serve as a compact navigation label and a research finding.
PHASES=[
("First pilot","The controller declined to intervene",
"""A planted fault reduced Qwen’s held-out preferences from 8/8 to 7/8. The Q8 d1-Omni controller chose to skip. The score stayed at 7/8. In a separate 12-case CounterFact pilot it skipped every case again.

An earlier d1-2B attempt stopped during loading with a kernel decorator error. The completed series uses d1-Omni-600M. The failed run is retained for diagnosis and contributes no comparative score."""),
("Ranked evidence","Ranking the suspect rows changed no decisions",
"""The second prompt exposed ranked weight evidence. Even with a visible gap between candidates, the controller abstained again. The original behavior chart is identical to Phase 1 because the measured scores were the same."""),
("Causal evidence","The first edit targeted the wrong row",
"""The controller saw the effects of temporary interventions. It zeroed all 6,144 entries in row 282 at layer 2. The planted fault was row 740 at layer 10. The edit recovered just **2.8%** of the lost answer margin. The held-out count stayed at 7/8. The choice shows what the model did. Its internal reason for favoring layer 2 remains unknown."""),
("Compact prompts","A correct answer could hide a failed repair",
"""Two trials used shorter evidence descriptions, neutral option labels and scores averaged across four orderings. Both returned to 8/8 on held-out prompts. Both changed the wrong row. The answer margin recovered only 2.1% in one trial and moved another 1.3% away from baseline in the other. Counting preferred answers alone hid this difference."""),
("Measured effects","Trial outcomes helped locate three of four faults",
"""With measured behavior for candidate interventions, the controller located three planted faults. In the first trial, multiplying row 740 by 1/128 reversed the corruption and restored the original margin. The fourth trial missed row 1123 at layer 13. These small, constructed tests establish that the measured evidence can be useful. The search had already tried the edits for the controller."""),
("Repair data","Collecting labels for supervised decisions",
"""Temporary Qwen interventions supplied examples of what each option would do. Each case had eight trials. Separate evaluation prompts measured behavior beyond the prompts shown to the controller. The independent unit here is a case. Eight outcomes on one case share the same starting state."""),
("First training","Scores moved while the top choices stayed fixed",
"""Training updated 1,052,673 parameters of the native scorer while keeping the backbone frozen. On 12 held-out cases, the learned scores changed without changing the winners. The controller selected the right row on **4 of 9** faults, chose the exact inverse on none and left none of three clean cases alone. Margin recovery was 44.6% against 75% for the measured rule."""),
("Varied data","Adding examples where abstention is correct",
"""The next collection added clean inputs and faults for which none of the six tested edits helped. Those cases gave skipping a positive training target. A useful decision now required both finding a repair and recognizing when the available actions would fail."""),
("Retraining","A higher score came entirely from skipping",
"""Correct decisions rose from 9/20 to 12/20. The retrained policy skipped all 20 cases, correctly leaving five clean cases and seven cases without a useful edit alone. Repairs fell from 1/8 to 0/8. From this point on, the evaluation separates how often a controller acts from what its edits achieve."""),
("CounterFact data","Moving from injected damage to requested changes",
"""For each published CounterFact subject, the editor fitted six rank-one proposals. The controller could also skip. Preparation used the original prompt, one practice paraphrase and two visible neighbors. One more paraphrase and eight additional neighbors stayed hidden for evaluation. This changed the task from finding a known inverse to satisfying a new answer preference."""),
("Probe assistance","The external check accounted for the successes",
"""On 24 fresh subjects, the newly trained controller by itself skipped every edit. A check using measured responses on visible prompts produced 8 strict successes with that scorer, compared with 6 for Q8 plus the check and 7 for the measured rule. Only 16 subjects had a strict option available.

With the trained scorer and check, hidden neighbor accuracy fell from 82.3% to 57.8%. The high rewrite rate came at a substantial cost to related answers."""),
("Replay & transfer","Repeatable changes transferred weakly",
"""All 58 distinct selected edits reproduced on replay with zero recorded drift. The first two figures repeat the Phase 11 evidence. They represent the same subjects.

The separate zsRE test used a fixed editor. Rephrased token accuracy rose from 22.5% to 53.5%, with 3 strict successes in 16 cases and 26.4% locality accuracy. This transfer result belongs to the fixed editor and cannot be credited to d1’s choices."""),
("Independent choice","Five successes without a probe check",
"""On 24 new cases, the projected-input version used pre-edit information and chose 12 edits. **Five worked strictly and seven lost at least one previously correct nearby answer.** Neighbor accuracy fell from 77.6% to 70.8%. The measured-input variant made 11 edits with five successes and six harmful edits.

For MiniDisc, the projected controller chose layer 20 and scale 0.65. The hidden answer margin moved from −4.69 to +6.63. A model could now authorize an edit by itself within the six proposals. Damage prediction became the next question."""),
("Damage prediction","Learning to anticipate losses",
"""Training used 80 subjects and validation used 12. The test comprised 48 new subjects and 288 proposals. The side-effect score separated damaging from harmless proposals with AUROC 0.674. Its benefit score was near chance at 0.499.

At 24 edits per system, strict successes moved from 5 to 6 and individual losses fell from 44 to 31. Both estimates were imprecise. With its own cutoff, the new policy chose 19 edits and achieved four strict successes."""),
("Benefit prediction","Predicting benefit alongside damage",
"""Four policy designs and a refit of A were compared on 200 new CounterFact subjects. Development used 400 training subjects, including 140 from earlier work, and 80 for validation. The project recorded 4,080 six-option proposals across these splits and evaluated each fitted version across three seeds. B added evidence about predicted gains, C separated rewrite and damage targets, and D trained by comparing proposals in pairs.

At 100 edits, frozen A achieved 35 strict successes and lost 89 neighboring answers. D achieved 38 and lost 55. The paired 95% interval for the change in strict count was −7 to +15. The loss difference was clearer at −59 to −10. B had the strongest benefit ranking with AUROC 0.715. The replay reproduced 282 edits. D skipped all 40 zsRE cases at its own threshold."""),
("Generated edits","A generator learned strength but collapsed to one layer",
"""A and B selected fitted candidates. C used alignment and a learned step size. D used a numerical generator. E added frozen d1 context and F added damage prediction. The new editors chose among 24 down-projection matrices and generated weighted combinations of activation and gradient vectors. Each policy selected 100 of 200 fresh subjects.

B achieved 39 strict successes. D, E and F achieved 23, 19 and 16. Adding d1 context to D reduced individual losses from 133 to 40, though E also added a trainable projection. F lost 39 and chose layer 0 for all 200 proposals. Removing request context left F’s layer choices unchanged. None of C–F achieved a strict transfer on 50 zsRE edits."""),
("Direct control","d1 took control of the layer and update parameters",
"""The redesign fed 36 measurements per layer and a request representation into d1’s two decision-transformer blocks. Its native scorer ranked 24 layers. A linear readout set eight input-group scores, direction controls and a continuous strength. A fixed executor formed the rank-one update using Qwen activations and gradients, reduced overlap with two visible references and suppressed two blocks of 768 inputs when gating was enabled.

Training used 1,600 trials on 400 earlier subjects, plus 320 validation trials and 240 diagnostic trials. Sixteen supervised epochs trained the head and rank-eight adaptation. Six offline bandit epochs then favored actions with higher observed rewards. Each test decision preceded hidden evaluation.

In the old generator, equalizing activation and gradient norms reduced layer-0 choices from 80/80 to 37/80. The new supervised E chose layer 0 on 90/200 test subjects. After reinforcement, F chose it on 133/200. Removing request context changed nine choices. Layer concentration persisted."""),
("Multiple layers","Spreading the edit increased collateral damage",
"""H used the two highest-ranked layers and I used three. Both kept F’s selected subjects and total update norm budget. Strict successes rose from 15 to 18 and 20. Harmful edits rose from 17 to 25 and 36, and individual losses rose from 32 to 51 and 67.

For three layers versus one, the paired 95% interval for the gain in successes ran from −2 to +12. The increase in harmful edits was between +11 and +28. The experiment gives stronger evidence for added harm than for added benefit."""),
("Persistence","Most isolated successes survived ten edits",
"""The test applied precomputed patches in ten sequences of ten subjects per policy. F retained 13 of its 15 isolated successes. H retained 17 of 18. Other cases became successful in sequence, bringing the final counts to 19 and 21. The two policies lost 34 and 50 nearby prompts at the end.

Reloading the saved sequences reproduced all 200 final subject checks with zero measured drift. The patches were fixed in advance. This checks replay and interference over ten updates. An editor that replans after each change remains untested.""")
]
CAPTIONS=[
"Planted fault · answer preferences|CounterFact pilot · before and after|CounterFact pilot · controller decisions",
"Ranked evidence · answer preferences","First intervention · behavior|First intervention · changed weights",
*[ '|'.join(f'Trial {k} · {name}' for k in range(1,count+1) for name in ['answer preferences','row changes']) for count in (2,4)],
"","Held-out repair comparison|Training and validation","","Varied-case results|Validation by training epoch","",
"CounterFact policy comparison|Changes to Qwen weights|Validation during training",
"CounterFact policies · replay reference|Changes to weights · replay reference|Fixed editor on zsRE",
"Decisions without an external check","Edit frequency and outcomes|Forecasting damage|Measured weight changes",
"Development and validation|Equal-budget comparison|Prediction quality|Coverage and outcomes|Weight changes|Transfer and general capabilities",
"Equal-budget outcomes|Layer selection|Training dynamics|Update measurements|External benchmarks",
"Policy training and validation|Layer evidence and selection|Isolated edits at an equal budget",
"Multiple layers under a shared budget","Retention across ten edits|Transfer and capability checks"]

import gzip
from collections import defaultdict
sources={int(p.name[:2]):p for p in sorted(archive_files) if p.parent==Path('archive/milestone_01')}
paths={k:p for k,p in sources.items() if k>=15}
for p in sorted(archive_files):
    if p.parent!=R:continue
    paths[0 if p.name=='01_weight_editing_executed.ipynb' else int(p.name[:2])]=p
assert sorted(paths)==list(range(18))
def nbkey(i):return 17 if i in (18,19) else i
books={i:read(p)['cells'] for i,p in paths.items()}
def output(i,c,j):
    return ''.join(books[nbkey(i)][c]['outputs'][j]['data']['text/markdown'])
def tab(i,c,j):return table(output(i,c,j))
def btn(i,title,kind='book'):
    return f'<button data-{kind}="{nbkey(i)}">{title}</button>'
def checkhtml(s):
    for tag in re.findall('<[^>]*>',s):
        if re.fullmatch(r'</?(?:details|summary|table|p|b|pre|th|td|tr|ul|li)>|</a>|<a href="runs/[\w./-]+">',tag) is None:
            raise ValueError(tag)
    return s
disk=defaultdict(list)
for p in sorted(R.rglob('*.png')):disk[sha(p)].append(p)
figs=defaultdict(list)
fingerprints={}
traces=[]
readers={}
for n,cells in sorted(books.items()):
    body=[]
    for i,c in enumerate(cells):
        src=''.join(c['source'])
        if c['cell_type']=='markdown':
            body.append('<div class="prose">'+md(src)+'</div>')
        else:
            body.append(f'<div class="label">Cell {i+1} · {esc(c["cell_type"])}</div><pre class="code">'+esc(src)+'</pre>')
        for j,o in enumerate(c.get('outputs',[])):
            data=o.get('data',{})
            if 'image/png' in data:
                phase=n if n!=17 else (17 if i<7 else 18 if i<9 else 19)
                raw=base64.b64decode(''.join(data['image/png']))
                assert raw.startswith(b'\x89PNG\r\n\x1a\n')
                sha256=digest(raw)
                ix=len(figs[phase])
                cap=CAPTIONS[phase-1].split('|')[ix]
                num=f'{phase:02}.{ix+1}'
                fid='fig'+num.replace('.','-')
                other=fingerprints.setdefault(sha256,num)
                dup='' if other==num else f' · Same image as Fig. {other}'
                desc=f'Fig. {num} · {cap}'
                png=base64.b64encode(raw).decode()
                refs=' · '.join(link(p,str(p)) for p in disk.get(sha256,[])) or 'Stored in the notebook output only'
                orig=link(paths[n])+f' · Cell {i+1}, output {j+1}{dup}<br>{refs}<br>SHA-256 <code>{sha256}</code>'
                figs[phase].append(f'''<figure id="{fid}"><button class="enlarge" aria-label="Enlarge {desc}"><img loading="lazy" src="data:image/png;base64,{png}" alt="{desc}"></button><figcaption><b>{num}</b> {cap}</figcaption>{fold('Image source &amp; checksum',orig)}</figure>''')
                body.append(f'<img data-img="{fid}" alt="{desc}"><small>{desc}</small>')
            elif 'text/markdown' in data:body.append(tab(n,i,j))
            elif 'text/html' in data:
                h=checkhtml(''.join(data['text/html']))
                if i=={15:9,16:12,17:13}.get(n) and j in [1,3]:
                    cases=re.findall('<details><summary>(.*?)</summary>(.*?)</details>',h,re.S)
                    kind='CounterFact' if j==1 else 'zsRE'
                    traces.extend([n,kind,html.unescape(title),content] for title,content in cases)
                    assert len(cases)==(200 if j==1 else 40 if n==15 else 100)
                    body.append(btn(n,f'Browse {len(cases)} saved subject traces','trace'))
                else:body.append(h)
            else:
                txt='\n'.join(o.get('traceback',[])) or ''.join(o.get('text',data.get('text/plain','')))
                body.append('<pre>'+esc(re.sub(r'\x1b\[[\d;]*m','',txt))+'</pre>')
    readers[n]=''.join(body)
assert not set(disk)-fingerprints.keys()
assert len(fingerprints)==46 and sum(map(len,figs.values()))==49
assert len(traces)==840
# Independently recompute the isolated matched counts from original margins.
M=R/'milestone1'
dec=read(M/'decisions.json')
totals=defaultdict(collections.Counter)
records=[]
for ix,d in enumerate(dec[:200]):
    with gzip.open(M/f'outcomes/{ix}.gz') as f:r=json.load(f)
    assert r['id']==d['id']
    records.append(r)
    a=r['before']
    for arm in 'ABCDEFGSHI':
        v=r[arm]
        b=v['after']
        lost=sum(old>0 and new<=0 for old,new in zip(a[2:10],b[2:10],strict=True))
        strict=int(b[0]>0 and b[1]>0 and a[1]<=0 and lost==0)
        assert (strict,lost,int(lost>0))==(v['strict'],v['lost'],v['harm'])
        if d[arm]['matched']:
            totals[arm].update(edits=1,strict=strict,harm=int(lost>0),lost=lost)
for arm,t in totals.items():
    assert ('| '+arm+' | '+' | '.join(str(t[k]) for k in ('edits','strict','harm','lost'))+' |') in output(17,5,1)
assert read(M/'reload_chains.done')['max_drift']==0
def example(ix):
    d,r=dec[ix],records[ix]
    v=r['F']
    u=v['change'][0]
    assert d['F']['matched']
    before,after=r['before'],v['after']
    return f'''<div class="example"><div class="label">{'Strict success' if v['strict'] else 'Harmful edit'} · {d['id']}</div>
    <h4>{esc(d['subject'])}</h4><p>{esc(d['original'])} → {esc(d['target'])}</p>
    Layer {u['layer']} · strength {u['strength']:.3f}<br>{u['entries_changed']:,} entries changed<br>Update L2 norm {u['delta_l2']:.3f}<br>
    Original margin {before[0]:+.2f} → {after[0]:+.2f}<br>Hidden margin {before[1]:+.2f} → {after[1]:+.2f}<br>
    Nearby answers lost <b>{v['lost']}</b><p><button data-case="{d['id']}">Compare decisions</button> {link(M/f'outcomes/{ix}.gz','Raw scores')}</p></div>'''
assert records[0]['F']['strict'] and records[28]['F']['harm']
# Add direct links for high-value evidence. The full ledger below includes all run files.
ev=defaultdict(list)
pilot=sorted(p.parent for p in R.glob('2026*/report.md'))
for p,n in zip(pilot,[1,2,3,4,4,5,5,5,5],strict=True):
    num=pilot.index(p)+1
    ev[n].append(f'Run {num:02} · '+' · '.join(link(p/key) for key in ('before_and_after.json','decision_trace.jsonl','manifest.json','report.md')))
def add(ids,base,files):
    for n in ids:
        ev[n].append(' · '.join(link(base/f) for f in files.split()))
add([1],R,'omni_qwen_gpu_preflight.json d1_omni_600m_q8_smoke.json jevos_v4_q8_smoke.json')
add([1],next(R.glob('counterfact-2026*')),'benchmark.json report.md decision_trace.jsonl')
add([3],R,'causal_evidence_order_replay.json')
add([4],R,'compact_evidence_representation_replay.json')
for n,base,tag in [(6,R/'supervised-20261213T144810Z','supervised'),(8,R/'varied-20261213T164531Z','varied_supervised')]:
    add([n],base,'qwen_collection.json qwen_edit_cases.jsonl')
    add([n+1],base,f'{tag}_report.md {tag}_results.json decision_trace.jsonl')
cf=next(R.glob('counterfact-ranked*'))
add([10],cf,'protocol.json counterfact_candidates.jsonl counterfact_collection.json')
add([11],cf,'counterfact_research_report.md counterfact_heldout_results.json decision_trace.jsonl')
add([12],cf,'counterfact_retest.json zsre_transfer_protocol.json zsre_transfer_results.json')
add([13],R/'counterfact-direct-20261213','direct_counterfact_report.md protocol.json direct_results.json direct_decisions.jsonl counterfact_retest.json')
add([14],R/'locality-20261214','protocol.json report.md comparison.json decisions.json training.json counterfact_retest.json prediction_intervals.json')
add([15],R/'phase15','protocol.json metrics.json test_decisions.json zs_decisions.json locked.json checkpoints.json replay.done stages.jsonl')
add([16],R/'phase16','protocol.json learning.json decisions.json verify.done monitor.jsonl')
add([17,18,19],M,'protocol.json decisions.json freeze.done actions.gz curves.json monitor.jsonl')
add([19],M,'chains patches reload_chains.done boolean.done general.done')
for n,p in paths.items():
    if n and n<15:
        for q in sorted(R.glob(f'{n:02}_*.json')):ev[n].append(link(q))
extras={
1:btn(0,'Inspect interrupted run')+' '+link(paths[0],'Interrupted notebook'),
5:table("""| Trial | Chosen layer / row | Multiplier | Margin recovered |
|---|---:|---:|---:|
|1|10 / 740|1/128|100.0%|
|2|14 / 1441|1/32|96.0%|
|3|11 / 1123|1/128|98.1%|
|4|0 / 1201|1/16|2.6%|"""),
14:fold('Full results and intervals from the notebook',tab(14,7,1)),
15:fold('All versions, checkpoints and secondary tests',tab(15,7,1)),
16:tab(16,3,0)+fold('Free decisions, paired comparisons and context tests',tab(16,3,3)+tab(16,5,0)+tab(16,5,2)+tab(16,7,2))+fold('Transfer, capability tests and resources',tab(16,9,0)+tab(16,9,1)+tab(16,12,4)),
17:'''<h4>Which controller made each decision?</h4>'''+table('| ID |'+''.join(books[17][0]['source']).split('| ID |',1)[1].split('\n\n')[0])+
'''<h4>CounterFact · 100 edits per policy</h4><p>Each policy could pick its own half of 200 subjects. Source, rephrase and neighbor rates include skipped subjects. The counts below agree with a separate calculation from the original margins for all 2,000 subject and policy pairs.</p>'''+tab(17,5,1)+
'''<p>F had seven more strict successes than G, with a paired 95% interval from 0 to 13. G changes both initialization and request context. The effect of pretraining alone remains unresolved. Rotating the measurements across layers in S increased harmful edits from 17 to 74. This gives strong evidence that correct alignment matters.</p>'''+fold('Layer interventions and results with free skipping',tab(17,3,1)+tab(17,5,4))+
'''<h4>Two decisions under the same policy</h4><p>The first strict success and first harmful F edit in test order show how the same rule can have different effects. Positive margins favor the requested answer. The target is a counterfactual instruction.</p><div class="pair">'''+example(0)+example(28)+'</div>',
18:fold('Paired 95% intervals for all comparisons',tab(18,7,0)),
19:tab(19,9,0)+fold('All 20 sequences',tab(19,9,3))+'''<h4>How far did the results transfer?</h4>
<p>On 100 fresh zsRE cases, the earlier selector A achieved 5 strict successes at 50 edits. Every other policy had zero. F skipped all 100 at its validation cutoff. zsRE requires a newly correct hidden wording, exact target tokens on both wordings and preservation of all previously correct locality tokens.</p>
<p>BoolQ tests d1’s own yes/no scoring. F scored 2,410 of 3,270 versus 2,409 originally. On a fixed 280-question MMLU-Pro sample, Qwen averaged 33.3% after three isolated F edits compared with 33.9% originally. These repeated questions provide a limited check on general capabilities.</p>'''+fold('zsRE, BoolQ and MMLU-Pro tables',tab(19,11,0)+tab(19,11,1)+tab(19,11,2))+
fold('GPU stages and resource record',notes("The final run used an RTX 3050 laptop GPU with 6 GB VRAM, a 5 GiB system memory cap and swap disabled. The guard paused workers at 79°C and resumed them at 69°C. Two CUDA allocation warnings were recorded. All listed stages exited successfully with zero out-of-memory kills.")+tab(19,15,0))
}
for n,row in [(6,'52 | 32 | 8 | 12 | 416'),(8,'81 | 48 | 13 | 20 | 486'),(10,'68 | 32 | 12 | 24 | 408')]:
    extras[n]=table('| Cases | Training | Validation | Test | Trial edits |\n|---:|---:|---:|---:|---:|\n| '+row+' |')+'<small>Collection notebook · numerical outputs only</small>'

# Keep the large result files in place. Only hashes, references and notebook views travel.
adapters=(Path.home() / 'Models/DWSP-d1-omni-600M-scorer')
files=set()
for folder in [R,Path('data'),adapters]:
    files.update(p for p in folder.rglob('*') if p.is_file() and not any(x.startswith('.') for x in p.parts))
files.difference_update(archive_files)
files.add(BUNDLE)
files.add(Path('DWSP_master.ipynb'))
files.update(p for p in Path().glob('*.py') if p.name!='build_research_report.py')
files.update([Path('requirements.txt'),Path('README.md')])
ledger=[[str(p),p.stat().st_size,sha(p)] for p in sorted(files)]
groups={1:'Fault repair',6:'Supervised decisions',10:'Factual editing',14:'Predicting outcomes',16:'Generating updates',17:'First milestone'}
nav=''
sections=[]
for n,(short,title,detail) in enumerate(PHASES,1):
    key=nbkey(n)
    if n in groups:nav+=f'<div class="group">{groups[n]}</div>'
    nav+=f'<a href="#p{n}"><span>{n:02}</span>{esc(short)}</a>'
    entries=link(BUNDLE,'Original notebooks (ZIP)')+' · '+esc(str(paths[key]))
    tools=btn(n,'Read notebook')+(btn(n,'Inspect traces','trace') if n>=15 else '')
    evidence=fold('Local evidence &amp; run files','<p>'+entries+'</p>'+''.join('<p>'+v+'</p>' for v in ev[n]))
    batch=next(groups[i] for i in reversed(groups) if i<=n)
    gallery=''.join(figs[n])
    sections.append(f'''<section id="p{n}"><div class="label">Phase {n:02} &nbsp; / &nbsp; {batch}</div>
        <h2>{title}</h2>{notes(detail)}{extras.get(n,'')}<div class="actions">{tools}</div>{evidence}
        <div class="gallery">{gallery}</div></section>''')
css="""
:root{--ink:#162b39;--muted:#4d606a;--line:#cfd8d6;--accent:#00665e;--wash:#e2f1ed;--paper:#fafaf6;--rust:#963f25;--serif:Georgia,'Liberation Serif',serif}
*{box-sizing:border-box}html{scroll-padding-top:78px}body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.6 'Liberation Sans',Arial,sans-serif;font-variant-numeric:tabular-nums}
a{color:var(--accent);text-underline-offset:3px;overflow-wrap:anywhere}button,input,select{font:inherit;color:inherit}
button,select,input,.action{border:1px solid #b0c4c2;border-radius:5px;background:white;padding:9px 13px;font-size:14px}
button,select,.action{cursor:pointer;color:var(--accent);font-weight:600;text-decoration:none}
button:hover,.action:hover{background:var(--wash)}a:hover{text-decoration-thickness:2px}
:focus-visible{outline:3px solid #d7793b;outline-offset:3px}
header{background:var(--ink);position:sticky;top:0;z-index:3;color:white}
header>div,.wrap{max-width:1440px;margin:auto;padding:0 4vw}
header>div,.actions,.bar,.modalhead{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header>div{height:62px;flex-wrap:nowrap;gap:24px}header a{color:#eff8f7;text-decoration:none;font-size:14px}
header a:first-child{font:bold 21px var(--serif);letter-spacing:2px;margin-right:auto}
header span{color:#bcd2cf;font:13px Arial;letter-spacing:.3px;padding-left:18px;margin-left:10px;border-left:1px solid #829591}
.wrap{display:grid;grid-template-columns:214px minmax(0,1fr);gap:5vw}
nav{position:sticky;top:62px;max-height:calc(100vh - 62px);overflow-y:auto;align-self:start;padding:30px 15px 40px 0;scrollbar-width:thin}
nav a{display:block;color:var(--ink);font-size:14px;text-decoration:none;padding:4px 7px;border-radius:4px}
nav a span{color:var(--accent);font:12px monospace;padding-right:12px}nav a:hover,nav a.on{background:var(--wash);color:var(--accent)}
.group,.label{font:700 12px/1.45 'Liberation Sans',Arial,sans-serif;letter-spacing:1.65px;text-transform:uppercase;color:var(--accent)}
.group{font-size:10px;letter-spacing:1.3px;color:var(--muted);margin:16px 6px 5px}
main{min-width:0;max-width:1000px;padding-bottom:80px}section{padding:48px 0;border-bottom:1px solid var(--line)}
h1,h2,h3,h4{font-family:var(--serif);letter-spacing:-.025em;line-height:1.1;font-weight:500;margin:14px 0 20px}
h1{font-size:clamp(42px,4.85vw,74px);max-width:940px;line-height:1.02}
h2{font-size:clamp(32px,3vw,46px);max-width:890px}h3{font-size:30px}h4{font-size:26px;margin:30px 0 12px}
p{max-width:80ch;margin:12px 0}p,li{overflow-wrap:anywhere}
.lede{font-size:clamp(19px,1.58vw,23px);line-height:1.48;max-width:72ch}
.metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));border-top:2px solid var(--ink);border-bottom:1px solid var(--line);margin:28px 0 23px;padding:22px 0}
.metrics>div{padding:0 20px;border-left:1px solid var(--line);color:var(--muted);font-size:14px;line-height:1.4}
.metrics>div:first-child{padding-left:0;border:0}.metrics strong{display:block;font:normal 48px/1.14 var(--serif);color:var(--accent);letter-spacing:-1px}
.metrics>div:nth-child(2) strong{color:var(--rust)}.metrics b{display:block;color:var(--ink);font-size:16px;margin:6px 0}
.actions{margin:22px 0 14px}.actions>*:first-child,.primary{background:var(--accent);border-color:var(--accent);color:white}
.actions>*:first-child:hover,.primary:hover{background:#004b48}
small,.fine{font-size:14px;color:var(--muted)}.pair,.gallery{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}
.example{border-left:3px solid var(--accent);background:var(--wash);padding:20px;font-size:15px}.example:last-child{border-color:var(--rust);background:#f7ebe3}.example h4{margin-top:10px}
.example:last-child .label{color:var(--rust)}
.gallery:empty{display:none}.gallery{margin-top:24px;align-items:start}
figure{margin:0;min-width:0}figure:only-child,figure:last-child:nth-child(odd){grid-column:1/-1}
.enlarge{display:block;width:100%;background:white;cursor:zoom-in;border:1px solid var(--line);border-radius:2px;padding:4px}
.enlarge:hover{border-color:var(--accent);background:white}img{display:block;max-width:100%;height:auto;margin:auto}
figcaption{font-size:15px;line-height:1.45;padding:11px 0 5px}figcaption b{font:600 13px monospace;color:var(--accent);margin-right:7px}
details{margin:10px 0;padding:9px 0;border-block:1px solid var(--line);font-size:15px;overflow-wrap:anywhere}
summary{cursor:pointer;color:var(--accent);font-weight:bold;font-size:14px}details[open]>summary{margin-bottom:12px}
figure details{font-size:12px;border:none;margin:0;padding:0;color:var(--muted)}
figure summary{font-weight:400;font-size:12px;color:var(--muted)}
.scroll,.prose{overflow:auto}table{width:100%;font-size:14px;border-collapse:collapse;line-height:1.45;margin:15px 0}
th,td{padding:9px 10px;text-align:left;border-bottom:1px solid var(--line);min-width:48px}
th{color:white;background:var(--ink);font-weight:500}tbody tr:nth-child(odd){background:#edf2ef}tr:hover td{background:var(--wash)}
code,pre{font:13px/1.6 'Liberation Mono',monospace;overflow-wrap:anywhere}pre{white-space:pre-wrap;background:#f0f4f2;padding:16px}
pre.code{border-left:3px solid var(--accent);background:#e4efec}dialog{border:0;max-height:94vh;width:min(1240px,96vw);padding:0;background:white;color:inherit}
dialog::backdrop{background:#0a2533b8}.modalhead{position:sticky;top:0;background:white;padding:13px 20px;border-bottom:1px solid var(--line);z-index:2}
.modalhead b{margin-right:auto;overflow-wrap:anywhere}.modalbody{padding:20px;overflow-wrap:anywhere;font-size:15px}
.modalbody h1{font-size:36px}.modalbody h2{font-size:29px}.modalbody img{padding:12px 0}
#zoom{width:97vw}#zoomimg{cursor:zoom-in;max-height:79vh;object-fit:contain}#zoomimg.full{max-height:none;max-width:none;cursor:zoom-out}
#zoomarea{overflow:auto;max-height:80vh}.bar{margin:18px 0 10px}.bar input{min-width:130px;flex:1}
body:has(dialog[open]){overflow:hidden}
#files>div{font:13px/1.6 monospace;padding:10px 0;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
#files span{display:block;color:var(--muted);font:11px/1.6 monospace}.mobile{display:none}
@media(max-width:980px){
.wrap{display:block}nav,header span{display:none}.mobile{display:block;max-width:150px}header>div{gap:14px}
}
@media(max-width:690px){
body{font-size:16px}.gallery,.pair{display:block}figure,.example{margin-bottom:20px}section{padding:32px 0}
header a:first-child{font-size:17px}header a{font-size:13px}header>div{gap:10px}.mobile{max-width:106px;padding:7px}
.metrics{grid-template-columns:1fr;padding:0}.metrics>div,.metrics>div:first-child{padding:14px 0;border:0}
.metrics>div+div{border-top:1px solid var(--line)}.metrics strong{font-size:32px;float:left;min-width:102px;margin-right:8px}
.metrics b{margin:0 0 4px}.modalhead{padding:10px;font-size:13px;gap:6px}.modalhead b{max-width:60%}.modalbody{padding:10px}h1{font-size:40px}
}
@media print{header,nav,button:not(.enlarge),.actions,.bar,dialog,figure details,#files,.mobile{display:none!important}
.wrap{display:block;padding:0}body{background:white;color:black;font-size:11pt}section{padding:16pt 0}figure,.metrics,tr,.example{break-inside:avoid}
h1,h2,h3,h4{break-after:avoid}h1{font-size:36pt}h2{font-size:25pt}table,th,td{font-size:8pt;color:black;padding:4px}th{border-bottom:1px solid black}
.scroll{overflow:visible}.gallery{display:block}figure{margin:18pt auto}.enlarge img{max-height:75vh}.enlarge{border:0}}
"""

template="""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Can d1-Omni edit Qwen’s weights? · DWSP research report</title>
<style>@@css@@</style></head><body>
<header><div><a href="#overview">DWSP<span>Research report</span></a>
<select aria-label="Jump to phase" class="mobile" id="jump"><option value="overview">Phases</option>@@options@@</select>
<a href="DWSP_master.ipynb">Notebook</a><a href="#evidence">Evidence</a></div></header>
<div class="wrap"><nav aria-label="Contents"><a href="#overview">Overview</a><a href="#method">How to read the results</a>@@nav@@<a href="#evidence">Evidence index</a></nav>
<main><section id="overview">
<div class="label">Weight space programming &nbsp; / &nbsp; Phases 01–19 &nbsp; / &nbsp; 16 Dec 2026</div>
<h1>Can d1-Omni edit<br>Qwen’s weights?</h1>
<p class="lede">Yes, within a constrained editor. d1-Omni chose where to intervene and how strongly to change Qwen. It made fewer successful edits than the earlier selector, but it also damaged fewer nearby facts.</p>
<div class="metrics">
<div><strong>15/100</strong><b>Strict successes</b>27 for the earlier selector</div>
<div><strong>17/100</strong><b>Edits that caused harm</b>41 for the earlier selector</div>
<div><strong>13/15</strong><b>Successes retained</b>After ten cumulative edits</div>
</div>
<p>The final test compared policies on 200 fresh CounterFact subjects. Each could edit 100. The single-layer controller F lost 32 individual nearby answers, compared with 70 for selector A. F achieved <b>zero strict successes in 50 zsRE edits</b>. The results support targeted control, with no demonstrated general improvement to Qwen.</p>
<div class="actions"><a class="action" href="#p17">Read the milestone ↓</a><a class="action" href="#p1">Start at Phase 01</a><button data-trace="all">Browse 840 traces</button></div>
<p class="fine">LiquidAI d1-Omni-600M &nbsp; / &nbsp; Qwen3.5-2B-Base &nbsp; / &nbsp; RTX 3050 6 GB</p>
</section>
<section id="method"><div class="label">Study design</div><h2>What counts as a successful edit?</h2>
<p>A <b>strict CounterFact success</b> means the requested answer beats the old one on the original prompt, newly wins on an unseen rephrasing and preserves every previously correct answer among eight hidden neighbors. A <b>harmful edit</b> loses at least one such answer. <b>Lost</b> counts individual answers. An edit can fail without causing measured harm.</p>
<p>CounterFact deliberately requests changes that may contradict real facts. We compare the two completions by average log probability per token. A higher preference does not guarantee that Qwen will freely generate the new answer. CounterFact+ also tests nearby prompts prefixed with the new fact. KL measures how much the predicted token distribution moves. AUROC measures how well a score ranks outcomes, with 0.5 indicating chance.</p>
<h4>Who changes the weights?</h4>
<p>Qwen supplies the activations, gradients and responses. Early versions of d1 chose from edits that code had already constructed. By Phase 17, d1 ranked the layers and supplied parameters for a mathematical operation that updates a matrix. A rank-one change is the outer product of two vectors. The executor applies it under fixed constraints. The original model checkpoint remains intact.</p>
<h4>Which comparisons are fair?</h4>
<p>Compare policies within a phase. The subjects, available actions and model letters change across phases. Matched budgets allow different subjects, while free decisions use cutoffs chosen on validation data. In the final study the paired intervals resample subjects together 5,000 times with a single training seed and no adjustment for multiple comparisons.</p>
<p>Early repair tasks use planted faults. Later work uses published CounterFact, zsRE, BoolQ and MMLU-Pro data under local protocols. The results measure these specific splits and scoring rules. They cannot be read as official leaderboard scores. Replays check reproducibility on existing cases.</p>
<p class="fine">Select any graph to inspect the original PNG. Figure numbers identify the phase and image order. The source panel gives the notebook, one-based cell and output positions, and SHA-256 digest.</p>
</section>
@@sections@@
<section id="outlook"><div class="label">Interpretation</div><h2>What remains to be shown</h2>
<p>The strongest result is a measurable tradeoff. Compared with A, F made 12 fewer strict edits and 24 fewer harmful ones per 100 attempts. Both paired intervals excluded zero. F did no better than the supervised E on strict count. The controls leave the specific contribution of language pretraining open.</p>
<p>A useful next study would hold the numerical evidence and architecture fixed, change only pretraining or request context, and repeat training with several seeds. Lock a common test set, compare equal budgets and free decisions, and measure unrestricted generation alongside preference scores. Require improved transfer and preservation of neighboring answers before claiming a broader capability gain.</p></section>
<section id="evidence"><div class="label">Research archive</div><h2>Evidence index</h2>
<p>Open the <a href="DWSP_master.ipynb">master research notebook</a> to inspect the complete record in one place. Seventeen completed notebooks cover nineteen phases. Phases 17–19 share one notebook. The <a href="archive/milestone_01.zip">compressed archive</a> holds all 32 original files, including the interrupted Phase 1 execution. Open any phase to read its cells. The last three notebooks include 840 subject traces across two datasets. Some subjects may recur across experiments.</p>
<p><b>49 original graph placements · 46 distinct PNGs.</b> The report embeds each PNG from the saved output without re-encoding its pixels. All 36 separate PNG files in the run archive match embedded images. Eleven distinct images exist only in notebook outputs. Repeated figures keep their original positions.</p>
<div class="actions"><button data-trace="all">Search traces</button><button data-book="17">Read milestone notebook</button><button data-book="0">Failed execution</button></div>
<p>Search @@count@@ local files by name, path or SHA-256 digest. The list includes the data, source notebooks, experiment scripts, run records, trained adapters, individual patches and monitoring logs. Model shards are excluded. Local files open separately and require the project layout. Adapter links point to the local Models directory.</p>
<div class="bar"><input id="lookup" type="search" aria-label="Search evidence" placeholder="Try decisions.json, outcome, monitor or a case file"><select id="scope" aria-label="Evidence category"><option value="">All files</option><option value=".ipynb">Notebooks</option><option value=".png">PNG files</option><option value=".py">Python</option><option value="data/">Datasets</option><option value="/home/">Adapters</option><option value="runs/phase15/">Phase 15</option><option value="runs/phase16/">Phase 16</option><option value="runs/milestone1/">Phases 17–19</option></select></div>
<div class="bar"><small id="hits" aria-live="polite"></small><button id="prev">Previous</button><button id="next">Next</button></div>
<div id="files"></div>
<h4>Updating this report</h4>
<p>Keep the HTML beside DWSP_master.ipynb and preserve the archive and runs directories. Its text, graphs, notebook views and trace tables work offline. The original notebooks are read directly from archive/milestone_01.zip. Other evidence files remain in place. The builder reads saved records only. Update the phase descriptions and expected checks in <a href="build_research_report.py">build_research_report.py</a> when adding new experiments.</p>
<pre>.venv/bin/python -B build_research_report.py
.venv/bin/python -B build_research_report.py --check</pre>
<p class="fine">This edition documents the saved study through Phase 19. It verifies the image bytes and recomputes the final isolated counts. It performs no training or model inference.</p>
<a href="#overview">Back to overview ↑</a></section></main></div>
<dialog id="zoom" aria-label="Original notebook image"><div class="modalhead"><b id="zoomtitle"></b><a class="action" id="save">Save PNG</a><button id="size">Actual size</button><button class="close">Close</button></div><div id="zoomarea"><img id="zoomimg" alt=""></div></dialog>
<dialog id="reader" aria-label="Notebook viewer"><div class="modalhead"><b id="booktitle"></b><button class="close">Close</button></div><div class="modalbody" id="bookbody"></div></dialog>
<dialog id="cases" aria-label="Decision trace viewer"><div class="modalhead"><b>Decision traces</b><button class="close">Close</button></div><div class="modalbody">
<div class="bar"><input id="query" type="search" placeholder="Subject or case ID" aria-label="Search cases"><select id="cohort" aria-label="Trace phase"><option value="all">All phases</option><option value="15">Phase 15</option><option value="16">Phase 16</option><option value="17">Phases 17–19</option></select>
<select id="bench" aria-label="Dataset"><option value="">Both datasets</option><option>CounterFact</option><option>zsRE</option></select></div>
<small id="numcases" aria-live="polite"></small><div id="caselist"></div></div></dialog>
<script type="application/json" id="store">@@payload@@</script><script>@@js@@</script></body></html>"""

js="""
'use strict';
const $=id=>document.getElementById(id), {traces,readers,ledger,names}=JSON.parse($('store').textContent);
const safe=s=>{let t=document.createElement('span');t.textContent=s;return t.innerHTML};
function modal(el){if(!el.open)el.showModal();el.scrollTop=0}
function book(n){
 $('booktitle').textContent=names[n];
 $('bookbody').innerHTML=readers[n];
 $('bookbody').querySelectorAll('img[data-img]').forEach(i=>{i.src=$(i.dataset.img).querySelector('img').src;i.loading='lazy';i.style.cursor='zoom-in'});
 modal($('reader'))
}
function renderCases(){
 let q=$('query').value.trim().toLowerCase(),n=$('cohort').value,k=$('bench').value;
 let results=traces.filter(([phase,ds,title])=>(n=='all'||n==phase)&&(!k||ds==k)&&title.toLowerCase().includes(q));
 $('numcases').textContent=results.length+' matching records. Select a subject for the saved decisions and outcomes.';
 $('caselist').innerHTML=results.map(([phase,ds,title,content])=>'<details '+(results.length===1?'open':'')+'><summary>'+ (phase==17?'17–19':phase)+' / '+ds+' / '+safe(title)+'</summary><div class="scroll">'+content+'</div></details>').join('')
}
function cases(n,q=''){$('cohort').value=n;$('bench').value=q?'CounterFact':'';$('query').value=q;renderCases();modal($('cases'))}
for(let id of ['query','cohort','bench'])$(id).addEventListener('input',renderCases);
function scale(actual){$('zoomimg').classList.toggle('full',actual);$('size').textContent=actual?'Fit image':'Actual size'}
document.addEventListener('click',e=>{
 const b=e.target.closest('button'),fig=e.target.closest('figure')||$(e.target.dataset.img);
 if(b?.classList.contains('close'))return b.closest('dialog').close();
 if(b?.dataset.book)return book(b.dataset.book);
 if(b?.dataset.trace)return cases(b.dataset.trace);
 if(b?.dataset.case)return cases('17',b.dataset.case);
 if(e.target===$('zoomimg')||b===$('size'))return scale(!$('zoomimg').classList.contains('full'));
 if(fig && (b?.classList.contains('enlarge')||e.target.dataset.img)){
  let img=fig.querySelector('img');
  $('zoomtitle').textContent=img.alt;$('zoomimg').src=img.src;$('zoomimg').alt=img.alt;
  $('save').href=img.src;$('save').download='DWSP-'+fig.id+'.png';scale(false);modal($('zoom'));$('zoomarea').scrollTo(0,0)
 }
});
let start=0;
function find(){
 let query=$('lookup').value.toLowerCase().trim(),key=$('scope').value;
 let hits=ledger.filter(([path,size,hash])=>(!key||(key.startsWith('.')?path.endsWith(key):path.startsWith(key)))&&(path.toLowerCase().includes(query)||hash.includes(query)));
 $('hits').textContent=hits.length?(start+1)+'–'+Math.min(start+20,hits.length)+' of '+hits.length:'No matching files';
 $('prev').disabled=start===0;$('next').disabled=start+20>=hits.length;
 $('files').replaceChildren();
 for(let [p,size,hash] of hits.slice(start,start+20)){
  let a=document.createElement('a'),d=document.createElement('div'),s=document.createElement('span');
  a.href=p.split('/').map(encodeURIComponent).join('/');a.target='_blank';a.rel='noopener';a.textContent=p;
  s.textContent=size.toLocaleString()+' bytes · SHA-256 '+hash;d.append(a,s);$('files').append(d)
 }
}
$('prev').onclick=()=>{start-=20;find()};$('next').onclick=()=>{start+=20;find()};
for(let el of [$('lookup'),$('scope')])el.oninput=()=>{start=0;find()};
find();
$('jump').onchange=e=>location.hash=e.target.value;
const sections=[...document.querySelectorAll('main section')];
let last,queued=false;
function active(){
 queued=false;
 let id=sections.filter(s=>s.getBoundingClientRect().top<=140).at(-1)?.id||'overview';
 if(last===id)return;last=id;
 let current;
 document.querySelectorAll('nav a').forEach(a=>{let yes=a.hash==='#'+id;a.classList.toggle('on',yes);if(yes)current=a});
 if(current){let r=current.getBoundingClientRect();if(r.top<78||r.bottom>innerHeight)current.parentNode.scrollTop=current.offsetTop-innerHeight/2}
 $('jump').value=id.startsWith('p')?id:'overview'
}
window.addEventListener('scroll',()=>{if(!queued){queued=true;requestAnimationFrame(active)}},{passive:true});active();
window.addEventListener('beforeprint',()=>document.querySelectorAll('figure img').forEach(img=>img.loading='eager'))
"""
options=''.join(f'<option value="p{i}">{i:02} · {esc(p[0])}</option>' for i,p in enumerate(PHASES,1))
# Milestone 2 is kept in the single master. Use its actual PNG outputs, once.
from master_notebook import MASTER,verify
book=read(MASTER)
verify(book)
suite=[(i+1,c) for i,c in enumerate(book['cells']) if c['metadata'].get('dwsp_milestone')==2]
more_hashes=[]
if suite:
    import milestone2_results as results
    results.verify_section(book)
    by_kind={c['metadata'].get('dwsp_m2_kind'):(i,c) for i,c in suite if c['cell_type']=='code'}
    def rich(c,mime):
        return ''.join(next(o['data'][mime] for o in c['outputs'] if mime in o['data']))
    def m2text(c):return ''.join(c['source'])
    def local_md(s):
        return table(re.sub(r'<a id="[^"]+"></a>','',s).replace('#m2-index','#m2').replace('#contents','#overview').replace('#phase-','#p').replace('#m2-traces','#p27').replace('#m2-resources','#p27'))
    index=next(c for _,c in suite if 'id="m2-index"' in m2text(c))
    intro=m2text(index).split('**Phases**')[0].split('\n\n',1)[1]
    guide='<section id="m2"><div class="label">Milestone 02 &nbsp; / &nbsp; Phases 20–27</div><h2>Reliability and transfer</h2>'+local_md(intro)
    actions='<div class="actions"><button data-trace="20">Inspect 320 records</button><button data-book="20">Read notebook section</button></div>'
    sections.append(guide+actions+'</section>')
    nav+='<div class="group">Second milestone</div><a href="#m2">Reliability &amp; transfer</a>'
    reader=[guide.replace('<section id="m2">','')]
    short=['Pretraining','Layer evidence','Risk forecasts','Matrix choices','Reinforcement','Transfer','Baselines','Confirmation']
    for i,name in enumerate(short,20):
        num,cell=by_kind[str(i)]
        path=Path('DWSP_master.ipynb')
        raw=base64.b64decode(rich(cell,'image/png'),validate=True)
        h=digest(raw)
        more_hashes.append(h)
        cap=results.captions[i]
        nav+=f'<a href="#p{i}"><span>{i}</span>{esc(name)}</a>'
        options+=f'<option value="p{i}">{i} · {esc(name)}</option>'
        paragraph=m2text(book['cells'][num-2]).split('\n\n',1)[1].split('[Milestone 2 index]')[0]
        heading=f'<div class="label">Phase {i} &nbsp; / &nbsp; Milestone 2</div><h2>{esc(results.titles[i])}</h2>'
        data=table(rich(cell,'text/markdown'))
        body=heading+local_md(paragraph)
        fid=f'fig{i}-1'
        png=base64.b64encode(raw).decode('ascii')
        source=link(path)+f' · Cell {num}, output 2<br>SHA-256 <code>{h}</code>'
        gallery=f'<figure id="{fid}"><button class="enlarge" aria-label="Enlarge {esc(cap)}"><img loading="lazy" src="data:image/png;base64,{png}" alt="Fig. {i}.1 · {esc(cap)}"></button><figcaption><b>{i}.1</b> {esc(cap)}</figcaption>{fold("Image source &amp; checksum",source)}</figure>'
        reader.append(body+'<pre class="code">'+esc(m2text(cell))+'</pre>'+data+f'<img data-img="{fid}" alt="{esc(cap)}">')
        extra=''
        if i==27:
            resource=table(rich(by_kind['resources'][1],'text/markdown'))
            final=local_md(m2text(suite[-1][1]))
            extra=final+fold('Resource monitor, source files and reproducibility',resource)
            reader.extend(['<button data-trace="20">Browse decision records</button>',resource,rich(by_kind['programs'][1],'text/html'),final])
        sections.append(f'<section id="p{i}">'+body+'<div class="gallery">'+gallery+'</div>'+data+extra+actions+'</section>')
    check_trace=rich(by_kind['traces'][1],'text/html')
    assert check_trace==results.trace_html()
    traces.extend([20,ds,title,body] for ds,title,body in results.traces())
    readers[20]=''.join(reader)
    paths[20]=Path('DWSP_master.ipynb')
    assert len(traces)==1160 and len(set(more_hashes))==8
    template=template.replace('Phases 01–19','Phases 01–27').replace('study through Phase 19','study through Phase 27')
    template=template.replace('Both datasets','All datasets').replace('The last three notebooks include 840 subject traces across two datasets.', 'The first milestone contributes another 840 subject records.').replace('The final test compared policies','Milestone 1 compared policies')
    template=template.replace('In the final study the paired intervals resample subjects together 5,000 times with a single training seed and no adjustment for multiple comparisons.', 'The paired intervals resample subjects together 5,000 times without adjustment for multiple comparisons. Milestone 1 used one training seed. Milestone 2 averages over three fixed seeds for its main comparison.').replace('BoolQ and MMLU-Pro data','BoolQ, MMLU-Pro and MQuAKE data')
    new_metrics="""<div class="label" style="margin-top:22px">Milestone 2 · CounterFact · Three training seeds</div>
<div class="metrics">
<div><strong>14 vs 21</strong><b>Strict successes per 100 edits</b>Pretrained vs randomly initialized head, both trained</div>
<div><strong>10.3 → 6.3</strong><b>Harmful edits per 100</b>Supervised vs offline reward training</div>
<div><strong>5/600</strong><b>Layer choices changed</b>After removing the request vector</div>
</div>
<p>The validation winner missed all four study targets. None of the 13 policies tested on zsRE achieved a strict correction in 50 edits. A change in which answer Qwen prefers still leaves a gap to answering correctly in free generation.</p>"""
    template=re.sub(r'<div class="metrics">.*?</p>',lambda match:new_metrics+fold('Milestone 1 · Direct control on the earlier test set',match.group(0)),template,count=1,flags=re.S)
    template=template.replace('<a class="action" href="#p17">Read the milestone ↓</a>','<a class="action" href="#m2">Latest results · Milestone 2 ↓</a><a class="action" href="#p17">Milestone 1</a>')
    template=template.replace('Browse 840 traces','Browse 1,160 traces')
    template=template.replace('Seventeen completed notebooks cover nineteen phases.', 'Seventeen completed source notebooks cover Phases 1–19. The master holds eight additional phases and 320 new benchmark records.')
    template=template.replace('49 original graph placements · 46 distinct PNGs.', '57 original graph placements · 54 distinct PNGs.').replace('Eleven distinct images','Nineteen distinct images')
    template=template.replace('Read milestone notebook','Read Milestone 1').replace('<button data-book="0">','<button data-book="20">Read Milestone 2</button><button data-book="0">')
    template=template.replace('Phases 17–19</option>','Phases 17–19</option><option value="20">Phases 20–27</option>').replace('<option>zsRE</option>','<option>zsRE</option><option>MQuAKE</option>')
    template=template.replace('value="runs/milestone1/">Phases 17–19</option><option value="20">Phases 20–27</option>', 'value="runs/milestone1/">Phases 17–19</option><option value="runs/milestone2/">Phases 20–27</option>')
    js=js.replace("phase==17?'17–19':phase","phase==17?'17–19':phase==20?'20–27':phase")
    template=re.sub(r'<p class="lede">.*?</p>','<p class="lede">'+esc(results.lead())+'</p>',template,count=1)
    template=re.sub(r'<section id="outlook">.*?</section>','',template,count=1,flags=re.S)
    css+='\n.metrics strong{font-size:clamp(27px,2.8vw,40px)} #m2 .scroll,#p27 .scroll{overflow-wrap:anywhere} #p27 .scroll table{font-size:13px}.scroll{max-width:100%}#m2 .scroll{margin-top:10px}'

suite3=[(i+1,c) for i,c in enumerate(book['cells']) if c['metadata'].get('dwsp_milestone')==3]
if suite3:
    import milestone3_results as results3
    results3.verify_section(book)
    by_kind={c['metadata'].get('dwsp_m3_kind'):(i,c) for i,c in suite3 if c['cell_type']=='code'}
    def rich(c,mime):
        return ''.join(next(o['data'][mime] for o in c['outputs'] if mime in o['data']))
    def m3text(c):return ''.join(c['source'])
    def local_md3(s):
        return table(re.sub(r'<a id="[^"]+"></a>','',s).replace('#m3-index','#m3').replace('#contents','#overview').replace('#phase-','#p').replace('#m3-traces','#p35').replace('#m3-resources','#p35'))
    index=next(c for _,c in suite3 if 'id="m3-index"' in m3text(c))
    intro=m3text(index).split('**Phases**')[0].split('\n\n',1)[1]
    guide='<section id="m3"><div class="label">Milestone 03 &nbsp; / &nbsp; Phases 28–35</div><h2>Predicting the consequences of edits</h2>'+local_md3(intro)
    actions='<div class="actions"><button data-trace="28">Inspect 320 records</button><button data-book="28">Read notebook section</button></div>'
    sections.append(guide+actions+'</section>')
    nav+='<div class="group">Third milestone</div><a href="#m3">Predictions &amp; edits</a>'
    reader=[guide.replace('<section id="m3">','')]
    short=['Selection','Paired edits','Request context','Forecasts','Preference training','Feedback','Eight versions','Transfer']
    for i,name in enumerate(short,28):
        num,cell=by_kind[str(i)]
        path=Path('DWSP_master.ipynb')
        raw=base64.b64decode(rich(cell,'image/png'),validate=True)
        h=digest(raw)
        more_hashes.append(h)
        cap=results3.captions[i]
        nav+=f'<a href="#p{i}"><span>{i}</span>{esc(name)}</a>'
        options+=f'<option value="p{i}">{i} · {esc(name)}</option>'
        paragraph=m3text(book['cells'][num-2]).split('\n\n',1)[1].split('[Milestone 3 index]')[0]
        heading=f'<div class="label">Phase {i} &nbsp; / &nbsp; Milestone 3</div><h2>{esc(results3.titles[i])}</h2>'
        data=table(rich(cell,'text/markdown'))
        body=heading+local_md3(paragraph)
        fid=f'fig{i}-1'
        png=base64.b64encode(raw).decode('ascii')
        source=link(path)+f' · Cell {num}, output 2<br>SHA-256 <code>{h}</code>'
        gallery=f'<figure id="{fid}"><button class="enlarge" aria-label="Enlarge {esc(cap)}"><img loading="lazy" src="data:image/png;base64,{png}" alt="Fig. {i}.1 · {esc(cap)}"></button><figcaption><b>{i}.1</b> {esc(cap)}</figcaption>{fold("Image source &amp; checksum",source)}</figure>'
        reader.append(body+'<pre class="code">'+esc(m3text(cell))+'</pre>'+data+f'<img data-img="{fid}" alt="{esc(cap)}">')
        extra=''
        if i==35:
            resource=table(rich(by_kind['resources'][1],'text/markdown'))
            final=local_md3(m3text(suite3[-1][1]))
            extra=final+fold('Resource monitor, source files and reproducibility',resource)
            reader.extend(['<button data-trace="28">Browse decision records</button>',resource,rich(by_kind['programs'][1],'text/html'),final])
        sections.append(f'<section id="p{i}">'+body+'<div class="gallery">'+gallery+'</div>'+data+extra+actions+'</section>')
    check_trace=rich(by_kind['traces'][1],'text/html')
    assert check_trace==results3.trace_html()
    traces.extend([28,ds,title,body] for ds,title,body in results3.traces())
    readers[28]=''.join(reader)
    paths[28]=Path('DWSP_master.ipynb')
    assert len(traces)==1480 and len(set(more_hashes))==16

    template=template.replace('Phases 01–27','Phases 01–35').replace('study through Phase 27','study through Phase 35')
    template=template.replace('Latest results · Milestone 2 ↓','Milestone 2').replace('<a class="action" href="#m2">Milestone 2','<a class="action" href="#m3">Latest results · Milestone 3 ↓</a><a class="action" href="#m2">Milestone 2')
    template=template.replace('Browse 1,160 traces','Browse 1,480 traces').replace('57 original graph placements · 54 distinct PNGs.', '65 original graph placements · 62 distinct PNGs.').replace('Nineteen distinct images','Twenty-seven distinct images')
    template=template.replace('The master holds eight additional phases and 320 new benchmark records.','The master holds 16 additional phases and 640 new benchmark records.').replace('<button data-book="0">','<button data-book="28">Read Milestone 3</button><button data-book="0">')
    for key,new in [('20','28'),('runs/milestone2/','runs/milestone3/')]:
        part=f'<option value="{key}">Phases 20–27</option>'
        template=template.replace(part,part+f'<option value="{new}">Phases 28–35</option>')
    js=js.replace("phase==20?'20–27':phase","phase==20?'20–27':phase==28?'28–35':phase")
    template=re.sub(r'<p class="lede">.*?</p>',lambda _:'<p class="lede">'+esc(results3.lead())+'</p>',template,count=1)
    g,h=results3.total('G'),results3.total('H')
    latest=f"""<div class="label" style="margin-top:22px">Milestone 3 · d1 with online feedback vs its matched random-head control</div>
<div class="metrics">
<div><strong>{g[1]:.1f} vs {h[1]:.1f}</strong><b>Strict successes</b>Per 100 selected edits on CounterFact</div>
<div><strong>{g[2]:.1f} vs {h[2]:.1f}</strong><b>Harmful edits</b>Per 100 selected edits on CounterFact</div>
<div><strong>{sum(bool(t[3]) for t in results3.targets())} / 7</strong><b>Targets met by G</b>Across editing, forecasts and transfer</div>
</div>"""
    template=template.replace(new_metrics,latest+fold('Milestone 2 · Reliability and transfer',new_metrics))
    css+='\n#m3 .scroll, #p35 .scroll{overflow-wrap:anywhere}.metrics strong{font-size:clamp(24px,2.45vw,37px)}'

suite4=[(i+1,c) for i,c in enumerate(book['cells']) if c['metadata'].get('dwsp_milestone')==4]
if suite4:
    import milestone4_results as results4
    results4.verify_section(book)
    by_kind={c['metadata'].get('dwsp_m4_kind'):(i,c) for i,c in suite4 if c['cell_type']=='code'}
    def rich(c,mime):
        return ''.join(next(o['data'][mime] for o in c['outputs'] if mime in o['data']))
    def m4text(c):return ''.join(c['source'])
    def local_md4(s):
        return table(re.sub(r'<a id="[^"]+"></a>','',s).replace('#m4-index','#m4').replace('#contents','#overview').replace('#phase-','#p').replace('#m4-traces','#p45').replace('#m4-resources','#p45'))
    index=next(c for _,c in suite4 if 'id="m4-index"' in m4text(c))
    intro=m4text(index).split('**Phases**')[0].split('\n\n',1)[1]
    guide='<section id="m4"><div class="label">Milestone 04 &nbsp; / &nbsp; Phases 36–45</div><h2>Learning from Qwen’s internal traces</h2>'+local_md4(intro)
    actions='<div class="actions"><button data-trace="36">Inspect 320 records</button><button data-book="36">Read notebook section</button></div>'
    sections.append(guide+actions+'</section>')
    nav+='<div class="group">Fourth milestone</div><a href="#m4">Qwen traces</a>'
    reader=[guide.replace('<section id="m4">','')]
    short=['Trace capture','Partial traces','Interventions','Training edits','Input checks','Weight changes','Forecasts','Ten versions','Transfer','Verdict']
    for i,name in enumerate(short,36):
        num,cell=by_kind[str(i)]
        path=Path('DWSP_master.ipynb')
        raw=base64.b64decode(rich(cell,'image/png'),validate=True)
        h=digest(raw)
        more_hashes.append(h)
        cap=results4.captions[i]
        nav+=f'<a href="#p{i}"><span>{i}</span>{esc(name)}</a>'
        options+=f'<option value="p{i}">{i} · {esc(name)}</option>'
        paragraph=m4text(book['cells'][num-2]).split('\n\n',1)[1].split('[Milestone 4 index]')[0]
        heading=f'<div class="label">Phase {i} &nbsp; / &nbsp; Milestone 4</div><h2>{esc(results4.titles[i])}</h2>'
        data=table(rich(cell,'text/markdown'))
        body=heading+local_md4(paragraph)
        fid=f'fig{i}-1'
        png=base64.b64encode(raw).decode('ascii')
        source=link(path)+f' · Cell {num}, output 2<br>SHA-256 <code>{h}</code>'
        gallery=f'<figure id="{fid}"><button class="enlarge" aria-label="Enlarge {esc(cap)}"><img loading="lazy" src="data:image/png;base64,{png}" alt="Fig. {i}.1 · {esc(cap)}"></button><figcaption><b>{i}.1</b> {esc(cap)}</figcaption>{fold("Image source &amp; checksum",source)}</figure>'
        reader.append(body+'<pre class="code">'+esc(m4text(cell))+'</pre>'+data+f'<img data-img="{fid}" alt="{esc(cap)}">')
        extra=''
        if i==45:
            resource=table(rich(by_kind['resources'][1],'text/markdown'))
            final=local_md4(m4text(suite4[-1][1]))
            extra=final+fold('Resource monitor, source files and reproducibility',resource)
            reader.extend(['<button data-trace="36">Browse decision records</button>',resource,rich(by_kind['programs'][1],'text/html'),final])
        sections.append(f'<section id="p{i}">'+body+'<div class="gallery">'+gallery+'</div>'+data+extra+actions+'</section>')
    check_trace=rich(by_kind['traces'][1],'text/html')
    assert check_trace==results4.trace_html()
    traces.extend([36,ds,title,body] for ds,title,body in results4.traces())
    readers[36]=''.join(reader)
    paths[36]=Path('DWSP_master.ipynb')
    assert len(traces)==1800 and len(set(more_hashes))==26

    template=template.replace('16 Dec 2026</div>','17 Dec 2026</div>').replace('Phases 01–35','Phases 01–45').replace('study through Phase 35','study through Phase 45')
    template=template.replace('Latest results · Milestone 3 ↓','Milestone 3').replace('<a class="action" href="#m3">Milestone 3','<a class="action" href="#m4">Latest results · Milestone 4 ↓</a><a class="action" href="#m3">Milestone 3')
    template=template.replace('Browse 1,480 traces','Browse 1,800 traces').replace('65 original graph placements · 62 distinct PNGs.', '75 original graph placements · 72 distinct PNGs.').replace('Twenty-seven distinct images','Thirty-seven distinct images')
    template=template.replace('The master holds 16 additional phases and 640 new benchmark records.','The master holds 26 additional phases and 960 new benchmark records.').replace('<button data-book="0">','<button data-book="36">Read Milestone 4</button><button data-book="0">')
    for key,new in [('28','36'),('runs/milestone3/','runs/milestone4/')]:
        part=f'<option value="{key}">Phases 28–35</option>'
        template=template.replace(part,part+f'<option value="{new}">Phases 36–45</option>')
    js=js.replace("phase==28?'28–35':phase","phase==28?'28–35':phase==36?'36–45':phase")
    template=re.sub(r'<p class="lede">.*?</p>',lambda _:'<p class="lede">'+esc(results4.lead())+'</p>',template,count=1)
    g,h=results4.total('I'),results4.total('J')
    recent=f"""<div class="label" style="margin-top:22px">Milestone 4 · Trace-trained d1 vs matched random head</div>
<div class="metrics">
<div><strong>{g[1]:.1f} vs {h[1]:.1f}</strong><b>Strict successes</b>Per 100 selected edits on CounterFact</div>
<div><strong>{g[2]:.1f} vs {h[2]:.1f}</strong><b>Harmful edits</b>Per 100 selected edits on CounterFact</div>
<div><strong>{sum(bool(t[3]) for t in results4.targets())} / 10</strong><b>Targets met by I</b>Across editing, predictions and transfer</div>
</div>"""
    template=template.replace(latest,recent+fold('Milestone 3 · Predicting edit outcomes',latest))
    css+='\n#m4 .scroll, #p45 .scroll{overflow-wrap:anywhere}'

suite5=[(i+1,c) for i,c in enumerate(book['cells']) if c['metadata'].get('dwsp_milestone')==5]
if suite5:
    import milestone5_results as results5
    results5.verify_section(book)
    by_kind={c['metadata'].get('dwsp_m5_kind'):(i,c) for i,c in suite5 if c['cell_type']=='code'}
    def rich(c,mime):
        return ''.join(next(o['data'][mime] for o in c['outputs'] if mime in o['data']))
    def m5text(c):return ''.join(c['source'])
    def local_md5(s):
        return table(re.sub(r'<a id="[^"]+"></a>','',s).replace('#m5-index','#m5').replace('#contents','#overview').replace('#phase-','#p').replace('#m5-traces','#p57').replace('#m5-resources','#p57'))
    index=next(c for _,c in suite5 if 'id="m5-index"' in m5text(c))
    intro=m5text(index).split('**Phases**')[0].split('\n\n',1)[1]
    guide='<section id="m5"><div class="label">Milestone 05 &nbsp; / &nbsp; Phases 46–57</div><h2>Can a graph of Qwen’s weights improve editing?</h2>'+local_md5(intro)
    actions='<div class="actions"><button data-trace="46">Inspect 320 records</button><button data-book="46">Read notebook section</button></div>'
    sections.append(guide+actions+'</section>')
    nav+='<div class="group">Fifth milestone</div><a href="#m5">Weight graphs</a>'
    reader=[guide.replace('<section id="m5">','')]
    short=['Weight groups','Connections','Group removal','Training','Weight changes','Interventions','Forecasts','Twelve versions','Edge controls','Abstention','Transfer','Verdict']
    for i,name in enumerate(short,46):
        num,cell=by_kind[str(i)]
        path=Path('DWSP_master.ipynb')
        raw=base64.b64decode(rich(cell,'image/png'),validate=True)
        h=digest(raw)
        more_hashes.append(h)
        cap=results5.captions[i]
        nav+=f'<a href="#p{i}"><span>{i}</span>{esc(name)}</a>'
        options+=f'<option value="p{i}">{i} · {esc(name)}</option>'
        paragraph=m5text(book['cells'][num-2]).split('\n\n',1)[1].split('[Milestone 5 index]')[0]
        heading=f'<div class="label">Phase {i} &nbsp; / &nbsp; Milestone 5</div><h2>{esc(results5.titles[i])}</h2>'
        data=table(rich(cell,'text/markdown'))
        body=heading+local_md5(paragraph)
        fid=f'fig{i}-1'
        png=base64.b64encode(raw).decode('ascii')
        source=link(path)+f' · Cell {num}, output 2<br>SHA-256 <code>{h}</code>'
        gallery=f'<figure id="{fid}"><button class="enlarge" aria-label="Enlarge {esc(cap)}"><img loading="lazy" src="data:image/png;base64,{png}" alt="Fig. {i}.1 · {esc(cap)}"></button><figcaption><b>{i}.1</b> {esc(cap)}</figcaption>{fold("Image source &amp; checksum",source)}</figure>'
        reader.append(body+'<pre class="code">'+esc(m5text(cell))+'</pre>'+data+f'<img data-img="{fid}" alt="{esc(cap)}">')
        extra=''
        if i==57:
            resource=table(rich(by_kind['resources'][1],'text/markdown'))
            final=local_md5(m5text(suite5[-1][1]))
            extra=final+fold('Resource monitor, source files and reproducibility',resource)
            reader.extend(['<button data-trace="46">Browse decision records</button>',resource,rich(by_kind['programs'][1],'text/html'),final])
        sections.append(f'<section id="p{i}">'+body+'<div class="gallery">'+gallery+'</div>'+data+extra+actions+'</section>')
    check_trace=rich(by_kind['traces'][1],'text/html')
    assert check_trace==results5.trace_html()
    traces.extend([46,ds,title,body] for ds,title,body in results5.traces())
    readers[46]=''.join(reader)
    paths[46]=Path('DWSP_master.ipynb')
    assert len(traces)==2120 and len(set(more_hashes))==38

    from datetime import datetime, timezone, timedelta
    finished=datetime.fromtimestamp(results5.log[-1]['time'],timezone(timedelta(hours=5, minutes=30))).strftime('%d %b %Y')
    template=template.replace('17 Dec 2026</div>',finished+'</div>').replace('Phases 01–45','Phases 01–57').replace('study through Phase 45','study through Phase 57')
    template=template.replace('Latest results · Milestone 4 ↓','Milestone 4').replace('<a class="action" href="#m4">Milestone 4','<a class="action" href="#m5">Latest results · Milestone 5 ↓</a><a class="action" href="#m4">Milestone 4')
    template=template.replace('Browse 1,800 traces','Browse 2,120 traces').replace('75 original graph placements · 72 distinct PNGs.', '87 original graph placements · 84 distinct PNGs.').replace('Thirty-seven distinct images','Forty-nine distinct images')
    template=template.replace('The master holds 26 additional phases and 960 new benchmark records.','The master holds 38 additional phases and 1,280 new benchmark records.').replace('<button data-book="0">','<button data-book="46">Read Milestone 5</button><button data-book="0">')
    for key,new in [('36','46'),('runs/milestone4/','runs/milestone5/')]:
        part=f'<option value="{key}">Phases 36–45</option>'
        template=template.replace(part,part+f'<option value="{new}">Phases 46–57</option>')
    js=js.replace("phase==36?'36–45':phase","phase==36?'36–45':phase==46?'46–57':phase")
    template=re.sub(r'<p class="lede">.*?</p>',lambda _:'<p class="lede">'+esc(results5.lead())+'</p>',template,count=1)
    g,h=results5.total('K'),results5.total('L')
    graph_metrics=f"""<div class="label" style="margin-top:22px">Milestone 5 · Graph-trained d1 vs matched random head</div>
<div class="metrics">
<div><strong>{g[1]:.1f} vs {h[1]:.1f}</strong><b>Strict successes</b>Per 100 selected edits on CounterFact</div>
<div><strong>{g[2]:.1f} vs {h[2]:.1f}</strong><b>Harmful edits</b>Per 100 selected edits on CounterFact</div>
<div><strong>{sum(bool(t[3]) for t in results5.targets())} / 8</strong><b>Targets met by K</b>Across editing, predictions and transfer</div>
</div>"""
    template=template.replace(recent,graph_metrics+fold('Milestone 4 · Learning from traces',recent))
    css+='\n#m5 .scroll, #p57 .scroll{overflow-wrap:anywhere}'

end6=next((v['end'] for v in book['metadata']['dwsp']['sections'] if v['id']=='milestone-06'),len(book['cells']))
suite6=[(i+1,c) for i,c in enumerate(book['cells'][:end6]) if c['metadata'].get('dwsp_milestone')==6]
if suite6:
    import milestone6_results as results6
    results6.verify_section(book)
    by_kind={c['metadata'].get('dwsp_m6_kind'):(i,c) for i,c in suite6 if c['cell_type']=='code'}
    def rich(c,mime):
        return ''.join(next(o['data'][mime] for o in c['outputs'] if mime in o['data']))
    def m6text(c):return ''.join(c['source'])
    def local_md6(s):
        return table(re.sub(r'<a id="[^"]+"></a>','',s).replace('#m6-index','#m6').replace('#contents','#overview').replace('#phase-','#p').replace('#m6-traces','#p65').replace('#m6-resources','#p65'))
    index=next(c for _,c in suite6 if 'id="m6-index"' in m6text(c))
    intro=m6text(index).split('**Phases**')[0].split('\n\n',1)[1]
    guide='<section id="m6"><div class="label">Milestone 06 &nbsp; / &nbsp; Phases 58–65</div><h2>Can d1 predict the consequences of its edits?</h2>'+local_md6(intro)
    actions='<div class="actions"><button data-trace="58">Inspect 650 records</button><button data-book="58">Read notebook section</button></div>'
    sections.append(guide+actions+'</section>')
    nav+='<div class="group">Sixth milestone</div><a href="#m6">Predicting edits</a>'
    reader=[guide.replace('<section id="m6">','')]
    short=['Head adaptation','Query graphs','Training edits','Forecasts','Weight changes','Feedback','Fourteen versions','Transfer and verdict']
    for i,name in enumerate(short,58):
        num,cell=by_kind[str(i)]
        path=Path('DWSP_master.ipynb')
        raw=base64.b64decode(rich(cell,'image/png'),validate=True)
        h=digest(raw)
        more_hashes.append(h)
        cap=results6.captions[i]
        nav+=f'<a href="#p{i}"><span>{i}</span>{esc(name)}</a>'
        options+=f'<option value="p{i}">{i} · {esc(name)}</option>'
        paragraph=m6text(book['cells'][num-2]).split('\n\n',1)[1].split('[Milestone 6 index]')[0]
        heading=f'<div class="label">Phase {i} &nbsp; / &nbsp; Milestone 6</div><h2>{esc(results6.titles[i])}</h2>'
        data=table(rich(cell,'text/markdown'))
        body=heading+local_md6(paragraph)
        fid=f'fig{i}-1'
        png=base64.b64encode(raw).decode('ascii')
        source=link(path)+f' · Cell {num}, output 2<br>SHA-256 <code>{h}</code>'
        gallery=f'<figure id="{fid}"><button class="enlarge" aria-label="Enlarge {esc(cap)}"><img loading="lazy" src="data:image/png;base64,{png}" alt="Fig. {i}.1 · {esc(cap)}"></button><figcaption><b>{i}.1</b> {esc(cap)}</figcaption>{fold("Image source &amp; checksum",source)}</figure>'
        reader.append(body+'<pre class="code">'+esc(m6text(cell))+'</pre>'+data+f'<img data-img="{fid}" alt="{esc(cap)}">')
        extra=''
        if i==65:
            resource=table(rich(by_kind['resources'][1],'text/markdown'))
            final=local_md6(m6text(suite6[-1][1]))
            extra=final+fold('Resource monitor, source files and reproducibility',resource)
            reader.extend(['<button data-trace="58">Browse decision records</button>',resource,rich(by_kind['programs'][1],'text/html'),final])
        sections.append(f'<section id="p{i}">'+body+'<div class="gallery">'+gallery+'</div>'+data+extra+actions+'</section>')
    check_trace=rich(by_kind['traces'][1],'text/html')
    assert check_trace==results6.trace_html()
    traces.extend([58,ds,title,body] for ds,title,body in results6.traces())
    readers[58]=''.join(reader)
    paths[58]=Path('DWSP_master.ipynb')
    assert len(traces)==2770 and len(set(more_hashes))==46


    latest=datetime.fromtimestamp(results6.log[-1]['time'],timezone(timedelta(hours=5, minutes=30))).strftime('%d %b %Y')
    template=template.replace(finished+'</div>',latest+'</div>').replace('Phases 01–57','Phases 01–65').replace('study through Phase 57','study through Phase 65')
    template=template.replace('Latest results · Milestone 5 ↓','Milestone 5').replace('<a class="action" href="#m5">Milestone 5','<a class="action" href="#m6">Latest results · Milestone 6 ↓</a><a class="action" href="#m5">Milestone 5')
    template=template.replace('Browse 2,120 traces','Browse 2,770 traces').replace('87 original graph placements · 84 distinct PNGs.', '95 original graph placements · 92 distinct PNGs.').replace('Forty-nine distinct images','Fifty-seven distinct images')
    template=template.replace('The master holds 38 additional phases and 1,280 new benchmark records.','The master holds 46 additional phases and 1,930 new benchmark records.').replace('<button data-book="0">','<button data-book="58">Read Milestone 6</button><button data-book="0">')
    for key,new in [('46','58'),('runs/milestone5/','runs/milestone6/')]:
        part=f'<option value="{key}">Phases 46–57</option>'
        template=template.replace(part,part+f'<option value="{new}">Phases 58–65</option>')
    js=js.replace("phase==46?'46–57':phase","phase==46?'46–57':phase==58?'58–65':phase")
    template=re.sub(r'<p class="lede">.*?</p>',lambda _:'<p class="lede">'+esc(results6.lead())+'</p>',template,count=1)
    g,h=results6.total('M')/2,results6.total('N')/2
    recent6=f'''<div class="label" style="margin-top:22px">Milestone 6 · Combined d1 vs matched random head</div>
<div class="metrics">
<div><strong>{g[1]:.1f} vs {h[1]:.1f}</strong><b>Strict successes</b>Per 100 selected edits on CounterFact</div>
<div><strong>{g[2]:.1f} vs {h[2]:.1f}</strong><b>Harmful edits</b>Per 100 selected edits on CounterFact</div>
<div><strong>{sum(bool(t[3]) for t in results6.targets())} / 9</strong><b>Targets met by M</b>Across editing, predictions and transfer</div>
</div>'''
    template=template.replace(graph_metrics,recent6+fold('Milestone 5 · Weight graphs',graph_metrics))
    css+='\n#m6 .scroll, #p65 .scroll{overflow-wrap:anywhere}'

if any(v['id']=='performance-audit' for v in book['metadata']['dwsp']['sections']):
    import audit_results as ar
    ar.verify_section(book)
    (num,cell),=[(i,c) for i,c in enumerate(book['cells'],1) if c['metadata'].get('dwsp_audit')=='performance-audit']
    png=rich(cell,'image/png')
    h=digest(base64.b64decode(png,validate=True))
    more_hashes.append(h)
    source=link(Path('DWSP_master.ipynb'))+f' · Cell {num}, output 2<br>SHA-256 <code>{h}</code>'
    nav+='<a href="#performance-audit">Performance audit</a>'
    options+='<option value="performance-audit">Performance audit</option>'
    template=template.replace('95 original graph placements · 92 distinct PNGs.', '96 original graph placements · 93 distinct PNGs.').replace('Fifty-seven distinct images','Fifty-eight distinct images')
    template=template.replace('Latest results · Milestone 6 ↓</a>','Latest results · Milestone 6 ↓</a><a class="action" href="#performance-audit">Performance audit</a>')
    gallery=f'<figure id="fig-audit"><button class="enlarge" aria-label="Enlarge scoring comparison"><img loading="lazy" src="data:image/png;base64,{png}" alt="CounterFact panel timings for the original and short scoring paths"></button><figcaption>Original and accelerated scoring on the same 12 subjects</figcaption>{fold("Image source &amp; checksum",source)}</figure>'
    sections.append('<section id="performance-audit"><div class="label">Milestone 6 · Methods addendum</div><h2>'+esc(ar.title)+'</h2><div class="gallery">'+gallery+'</div>'+table(rich(cell,'text/markdown'))+'</section>')

if any(v['id']=='thermal-audit' for v in book['metadata']['dwsp']['sections']):
    import thermal_results as tr
    tr.verify_section(book)
    nav+='<a href="#thermal-audit">Thermal efficiency</a>'
    options+='<option value="thermal-audit">Thermal efficiency</option>'
    template=template.replace('96 original graph placements · 93 distinct PNGs.', '98 original graph placements · 95 distinct PNGs.').replace('Fifty-eight distinct images','Sixty distinct images')
    template=template.replace('<a class="action" href="#performance-audit">','<a class="action" href="#thermal-audit">Thermal efficiency</a><a class="action" href="#performance-audit">')
    thermal='<section id="thermal-audit"><div class="label">Milestone 6 · Methods addendum</div><h2>'+esc(tr.title)+'</h2>'
    for num,cell in enumerate(book['cells'],1):
        if 'dwsp_thermal' not in cell['metadata']:continue
        idx=cell['metadata']['dwsp_thermal']
        png=rich(cell,'image/png')
        h=digest(base64.b64decode(png,validate=True))
        more_hashes.append(h)
        source=link(Path('DWSP_master.ipynb'))+f' · Cell {num}, output 2<br>SHA-256 <code>{h}</code>'
        cap=['Time spent working and recovering across six scheduling strategies','GPU temperature during the longer paired trials'][idx]
        chart=f'<figure id="fig-thermal-{idx}"><button class="enlarge" aria-label="Enlarge {esc(cap)}"><img loading="lazy" src="data:image/png;base64,{png}" alt="{esc(cap)}"></button><figcaption>{esc(cap)}</figcaption>{fold("Image source &amp; checksum",source)}</figure>'
        thermal+=table(rich(cell,'text/markdown'))+chart
    sections.append(thermal+'</section>')
    css+='\n#thermal-audit .scroll{overflow-wrap:anywhere}#thermal-audit figure{max-width:1000px;margin:24px auto}'

end7=next((v['end'] for v in book['metadata']['dwsp']['sections'] if v['id']=='milestone-07'),len(book['cells']))
suite7=[(i+1,c) for i,c in enumerate(book['cells'][:end7]) if c['metadata'].get('dwsp_milestone')==7]
if suite7:
    import milestone7_results as results7
    results7.verify_section(book)
    by_kind={c['metadata'].get('dwsp_m7_kind'):(i,c) for i,c in suite7 if c['cell_type']=='code'}
    def rich(c,mime):
        return ''.join(next(o['data'][mime] for o in c['outputs'] if mime in o['data']))
    def m7text(c):return ''.join(c['source'])
    def local_md7(s):
        return table(re.sub(r'<a id="[^"]+"></a>','',s).replace('#m7-index','#m7').replace('#contents','#overview').replace('#phase-','#p').replace('#m7-traces','#p73').replace('#m7-resources','#p73'))
    index=next(c for _,c in suite7 if 'id="m7-index"' in m7text(c))
    intro=m7text(index).split('**Phases**')[0].split('\n\n',1)[1]
    guide='<section id="m7"><div class="label">Milestone 07 &nbsp; / &nbsp; Phases 66–73</div><h2>Can d1 evaluate and revise its own edits?</h2>'+local_md7(intro)
    actions='<div class="actions"><button data-trace="66">Inspect 650 records</button><button data-book="66">Read notebook section</button></div>'
    sections.append(guide+actions+'</section>')
    nav+='<div class="group">Seventh milestone</div><a href="#m7">Evaluating revisions</a>'
    reader=[guide.replace('<section id="m7">','')]
    short=['Selection vs editing','Weight groups','Calibration','Training outcomes','Self-correction','Abstention','Eight versions','Transfer and verdict']
    for i,name in enumerate(short,66):
        num,cell=by_kind[str(i)]
        path=Path('DWSP_master.ipynb')
        raw=base64.b64decode(rich(cell,'image/png'),validate=True)
        h=digest(raw)
        more_hashes.append(h)
        cap=results7.captions[i]
        nav+=f'<a href="#p{i}"><span>{i}</span>{esc(name)}</a>'
        options+=f'<option value="p{i}">{i} · {esc(name)}</option>'
        paragraph=m7text(book['cells'][num-2]).split('\n\n',1)[1].split('[Milestone 7 index]')[0]
        heading=f'<div class="label">Phase {i} &nbsp; / &nbsp; Milestone 7</div><h2>{esc(results7.titles[i])}</h2>'
        data=table(rich(cell,'text/markdown'))
        body=heading+local_md7(paragraph)
        fid=f'fig{i}-1'
        png=base64.b64encode(raw).decode('ascii')
        source=link(path)+f' · Cell {num}, output 2<br>SHA-256 <code>{h}</code>'
        gallery=f'<figure id="{fid}"><button class="enlarge" aria-label="Enlarge {esc(cap)}"><img loading="lazy" src="data:image/png;base64,{png}" alt="Fig. {i}.1 · {esc(cap)}"></button><figcaption><b>{i}.1</b> {esc(cap)}</figcaption>{fold("Image source &amp; checksum",source)}</figure>'
        reader.append(body+'<pre class="code">'+esc(m7text(cell))+'</pre>'+data+f'<img data-img="{fid}" alt="{esc(cap)}">')
        extra=''
        if i==73:
            resource=table(rich(by_kind['resources'][1],'text/markdown'))
            final=local_md7(m7text(suite7[-1][1]))
            extra=final+fold('Resource monitor, source files and reproducibility',resource)
            reader.extend(['<button data-trace="66">Browse decision records</button>',resource,rich(by_kind['programs'][1],'text/html'),final])
        sections.append(f'<section id="p{i}">'+body+'<div class="gallery">'+gallery+'</div>'+data+extra+actions+'</section>')
    check_trace=rich(by_kind['traces'][1],'text/html')
    assert check_trace==results7.trace_html()
    traces.extend([66,ds,title,body] for ds,title,body in results7.traces())
    readers[66]=''.join(reader)
    paths[66]=Path('DWSP_master.ipynb')
    assert len(traces)==3420 and len(more_hashes)==57
    latest7=datetime.fromtimestamp(results7.log[-1]['time'],timezone(timedelta(hours=5, minutes=30))).strftime('%d %b %Y')
    template=template.replace(latest+'</div>',latest7+'</div>').replace('Phases 01–65','Phases 01–73').replace('study through Phase 65','study through Phase 73')
    template=template.replace('<a class="action" href="#m6">Latest results · Milestone 6 ↓</a>','<a class="action" href="#m7">Latest results · Milestone 7 ↓</a><a class="action" href="#m6">Milestone 6</a>')
    template=template.replace('Browse 2,770 traces','Browse 3,420 traces').replace('98 original graph placements · 95 distinct PNGs.', '106 original graph placements · 103 distinct PNGs.').replace('Sixty distinct images','Sixty-eight distinct images')
    template=template.replace('The master holds 46 additional phases and 1,930 new benchmark records.','The master holds 54 additional phases and 2,580 new benchmark records.').replace('<button data-book="58">','<button data-book="66">Read Milestone 7</button><button data-book="58">')
    for key,new in [('58','66'),('runs/milestone6/','runs/milestone7/')]:
        part=f'<option value="{key}">Phases 58–65</option>'
        template=template.replace(part,part+f'<option value="{new}">Phases 66–73</option>')
    js=js.replace("phase==58?'58–65':phase","phase==58?'58–65':phase==66?'66–73':phase")
    template=re.sub(r'<p class="lede">.*?</p>',lambda _:'<p class="lede">'+esc(results7.lead())+'</p>',template,count=1)
    g,h=results7.total('G')/2,results7.total('H')/2
    recent7=f'''<div class="label" style="margin-top:22px">Milestone 7 · G versus H · Revised d1 and matched trained control</div>
<div class="metrics">
<div><strong>{g[1]:.1f} vs {h[1]:.1f}</strong><b>Strict successes</b>Per 100 selected edits on CounterFact</div>
<div><strong>{g[2]:.1f} vs {h[2]:.1f}</strong><b>Harmful edits</b>Per 100 selected edits on CounterFact</div>
<div><strong>{sum(bool(t[3]) for t in results7.targets())} / 9</strong><b>Targets met by G</b>Across editing, predictions and transfer</div>
</div>'''
    template=template.replace(recent6,recent7+fold('Milestone 6 · Combined d1 and matched control',recent6))
    css+='\n#m7 .scroll, #p73 .scroll{overflow-wrap:anywhere}'

end8=next((v['end'] for v in book['metadata']['dwsp']['sections'] if v['id']=='milestone-08'),len(book['cells']))
suite8=[(i+1,c) for i,c in enumerate(book['cells'][:end8]) if c['metadata'].get('dwsp_milestone')==8]
if suite8:
    import milestone8_results as results8
    results8.verify_section(book)
    by_kind={c['metadata'].get('dwsp_m8_kind'):(i,c) for i,c in suite8 if c['cell_type']=='code'}
    def rich(c,mime):
        return ''.join(next(o['data'][mime] for o in c['outputs'] if mime in o['data']))
    def m8text(c):return ''.join(c['source'])
    def local_md8(s):
        return table(re.sub(r'<a id="[^"]+"></a>','',s).replace('#m8-index','#m8').replace('#contents','#overview').replace('#phase-','#p').replace('#m8-traces','#p81').replace('#m8-resources','#p81'))
    index=next(c for _,c in suite8 if 'id="m8-index"' in m8text(c))
    intro=m8text(index).split('**Phases**')[0].split('\n\n',1)[1]
    guide='<section id="m8"><div class="label">Milestone 08 &nbsp; / &nbsp; Phases 74–81</div><h2>Can d1 predict harm and improve generated answers?</h2>'+local_md8(intro)
    actions='<div class="actions"><button data-trace="74">Inspect 650 records</button><button data-book="74">Read notebook section</button></div>'
    sections.append(guide+actions+'</section>')
    nav+='<div class="group">Eighth milestone</div><a href="#m8">Learning from answers</a>'
    reader=[guide.replace('<section id="m8">','')]
    short=['Effect of strength','Learning from text','Calibration','Internal changes','Abstention','Seven controllers','Generated answers','Transfer and verdict']
    for i,name in enumerate(short,74):
        num,cell=by_kind[str(i)]
        path=Path('DWSP_master.ipynb')
        raw=base64.b64decode(rich(cell,'image/png'),validate=True)
        h=digest(raw)
        more_hashes.append(h)
        cap=results8.captions[i]
        nav+=f'<a href="#p{i}"><span>{i}</span>{esc(name)}</a>'
        options+=f'<option value="p{i}">{i} · {esc(name)}</option>'
        paragraph=m8text(book['cells'][num-2]).split('\n\n',1)[1].split('[Milestone 8 index]')[0]
        heading=f'<div class="label">Phase {i} &nbsp; / &nbsp; Milestone 8</div><h2>{esc(results8.titles[i])}</h2>'
        data=table(rich(cell,'text/markdown'))
        body=heading+local_md8(paragraph)
        fid=f'fig{i}-1'
        png=base64.b64encode(raw).decode('ascii')
        source=link(path)+f' · Cell {num}, output 2<br>SHA-256 <code>{h}</code>'
        gallery=f'<figure id="{fid}"><button class="enlarge" aria-label="Enlarge {esc(cap)}"><img loading="lazy" src="data:image/png;base64,{png}" alt="Fig. {i}.1 · {esc(cap)}"></button><figcaption><b>{i}.1</b> {esc(cap)}</figcaption>{fold("Image source &amp; checksum",source)}</figure>'
        reader.append(body+'<pre class="code">'+esc(m8text(cell))+'</pre>'+data+f'<img data-img="{fid}" alt="{esc(cap)}">')
        extra=''
        if i==81:
            resource=table(rich(by_kind['resources'][1],'text/markdown'))
            final=local_md8(m8text(suite8[-1][1]))
            extra=final+fold('Resource monitor, source files and reproducibility',resource)
            reader.extend(['<button data-trace="74">Browse decision records</button>',resource,rich(by_kind['programs'][1],'text/html'),final])
        sections.append(f'<section id="p{i}">'+body+'<div class="gallery">'+gallery+'</div>'+data+extra+actions+'</section>')
    check_trace=rich(by_kind['traces'][1],'text/html')
    assert check_trace==results8.trace_html()
    traces.extend([74,ds,title,body] for ds,title,body in results8.traces())
    readers[74]=''.join(reader)
    paths[74]=Path('DWSP_master.ipynb')
    assert len(traces)==4070 and len(more_hashes)==65
    latest8=datetime.fromtimestamp(results8.log[-1]['time'],timezone(timedelta(hours=5, minutes=30))).strftime('%d %b %Y')
    template=template.replace(latest7+'</div>',latest8+'</div>').replace('Phases 01–73','Phases 01–81').replace('study through Phase 73','study through Phase 81')
    template=template.replace('<a class="action" href="#m7">Latest results · Milestone 7 ↓</a>','<a class="action" href="#m8">Latest results · Milestone 8 ↓</a><a class="action" href="#m7">Milestone 7</a>')
    template=template.replace('Browse 3,420 traces','Browse 4,070 traces').replace('106 original graph placements · 103 distinct PNGs.', '114 original graph placements · 111 distinct PNGs.').replace('Sixty-eight distinct images','Seventy-six distinct images')
    template=template.replace('The master holds 54 additional phases and 2,580 new benchmark records.','The master holds 62 additional phases and 3,230 new benchmark records.').replace('<button data-book="66">','<button data-book="74">Read Milestone 8</button><button data-book="66">')
    for key,new in [('66','74'),('runs/milestone7/','runs/milestone8/')]:
        part=f'<option value="{key}">Phases 66–73</option>'
        template=template.replace(part,part+f'<option value="{new}">Phases 74–81</option>')
    js=js.replace("phase==66?'66–73':phase","phase==66?'66–73':phase==74?'74–81':phase")
    template=re.sub(r'<p class="lede">.*?</p>',lambda _:'<p class="lede">'+esc(results8.lead())+'</p>',template,count=1)
    g,h=results8.total('F')/2,results8.total('G')/2
    recent8=f'''<div class="label" style="margin-top:22px">Milestone 8 · F versus G · Generated-answer training with pretrained and control heads</div>
<div class="metrics">
<div><strong>{g[1]:.1f} vs {h[1]:.1f}</strong><b>Strict successes</b>Per 100 selected edits on CounterFact</div>
<div><strong>{g[2]:.1f} vs {h[2]:.1f}</strong><b>Harmful edits</b>Per 100 selected edits on CounterFact</div>
<div><strong>{sum(bool(t[3]) for t in results8.targets())} / 10</strong><b>Targets met by F</b>Across editing, predictions and transfer</div>
</div>'''
    template=template.replace(recent7,recent8+fold('Milestone 7 · Revised d1 and matched control',recent7))
    css+='\n#m8 .scroll, #p81 .scroll{overflow-wrap:anywhere}'

end9=next((v['end'] for v in book['metadata']['dwsp']['sections'] if v['id']=='milestone-09'),len(book['cells']))
suite9=[(i+1,c) for i,c in enumerate(book['cells'][:end9]) if c['metadata'].get('dwsp_milestone')==9]
if suite9:
    import milestone9_results as results9
    results9.verify_section(book)
    by_kind={c['metadata'].get('dwsp_m9_kind'):(i,c) for i,c in suite9 if c['cell_type']=='code'}
    def rich(c,mime):
        return ''.join(next(o['data'][mime] for o in c['outputs'] if mime in o['data']))
    def m9text(c):return ''.join(c['source'])
    def local_md9(s):
        return table(re.sub(r'<a id="[^"]+"></a>','',s).replace('#m9-index','#m9').replace('#contents','#overview').replace('#phase-','#p').replace('#m9-traces','#p86').replace('#m9-resources','#p86'))
    index=next(c for _,c in suite9 if 'id="m9-index"' in m9text(c))
    intro=m9text(index).split('**Phases**')[0].split('\n\n',1)[1]
    guide='<section id="m9"><div class="label">Milestone 09 &nbsp; / &nbsp; Phases 82–86</div><h2>Does decision-head pretraining improve weight editing?</h2>'+local_md9(intro)
    actions='<div class="actions"><button data-trace="82">Inspect 1,050 records</button><button data-book="82">Read notebook section</button></div>'
    sections.append(guide+actions+'</section>')
    nav+='<div class="group">Ninth milestone</div><a href="#m9">Final evaluation</a>'
    reader=[guide.replace('<section id="m9">','')]
    short=['Study design','Independent test','Matched methods','Reproducibility','Conclusions']
    for i,name in enumerate(short,82):
        num,cell=by_kind[str(i)]
        path=Path('DWSP_master.ipynb')
        raw=base64.b64decode(rich(cell,'image/png'),validate=True)
        h=digest(raw)
        more_hashes.append(h)
        cap=results9.captions[i]
        nav+=f'<a href="#p{i}"><span>{i}</span>{esc(name)}</a>'
        options+=f'<option value="p{i}">{i} · {esc(name)}</option>'
        paragraph=m9text(book['cells'][num-2]).split('\n\n',1)[1].split('[Milestone 9 index]')[0]
        heading=f'<div class="label">Phase {i} &nbsp; / &nbsp; Milestone 9</div><h2>{esc(results9.titles[i])}</h2>'
        data=table(rich(cell,'text/markdown'))
        body=heading+local_md9(paragraph)
        fid=f'fig{i}-1'
        png=base64.b64encode(raw).decode('ascii')
        source=link(path)+f' · Cell {num}, output 2<br>SHA-256 <code>{h}</code>'
        gallery=f'<figure id="{fid}"><button class="enlarge" aria-label="Enlarge {esc(cap)}"><img loading="lazy" src="data:image/png;base64,{png}" alt="Fig. {i}.1 · {esc(cap)}"></button><figcaption><b>{i}.1</b> {esc(cap)}</figcaption>{fold("Image source &amp; checksum",source)}</figure>'
        reader.append(body+'<pre class="code">'+esc(m9text(cell))+'</pre>'+data+f'<img data-img="{fid}" alt="{esc(cap)}">')
        extra=''
        if i==86:
            resource=table(rich(by_kind['resources'][1],'text/markdown'))
            final=local_md9(m9text(suite9[-1][1]))
            extra=final+fold('Resource monitor, source files and reproducibility',resource)
            reader.extend(['<button data-trace="82">Browse decision records</button>',resource,rich(by_kind['programs'][1],'text/html'),final])
        sections.append(f'<section id="p{i}">'+body+'<div class="gallery">'+gallery+'</div>'+data+extra+actions+'</section>')
    check_trace=rich(by_kind['traces'][1],'text/html')
    assert check_trace==results9.trace_html()
    traces.extend([82,ds,title,body] for ds,title,body in results9.traces())
    readers[82]=''.join(reader)
    paths[82]=Path('DWSP_master.ipynb')
    assert len(traces)==5120 and len(more_hashes)==70
    latest9=datetime.fromtimestamp(results9.log[-1]['time'],timezone(timedelta(hours=5, minutes=30))).strftime('%d %b %Y')
    template=template.replace(latest8+'</div>',latest9+'</div>').replace('Phases 01–81','Phases 01–86').replace('study through Phase 81','study through Phase 86')
    template=template.replace('<a class="action" href="#m8">Latest results · Milestone 8 ↓</a>','<a class="action" href="#m9">Final results · Milestone 9 ↓</a><a class="action" href="output/pdf/DWSP_paper.pdf">Research paper ↗</a><a class="action" href="#m8">Milestone 8</a>')
    template=template.replace('Browse 4,070 traces','Browse 5,120 traces').replace('114 original graph placements · 111 distinct PNGs.', '119 original graph placements · 116 distinct PNGs.').replace('Seventy-six distinct images','Eighty-one distinct images')
    template=template.replace('The master holds 62 additional phases and 3,230 new benchmark records.','The master holds 67 additional phases and 4,280 new benchmark records.').replace('<button data-book="74">','<button data-book="82">Read Milestone 9</button><button data-book="74">')
    for key,new in [('74','82'),('runs/milestone8/','runs/milestone9/')]:
        part=f'<option value="{key}">Phases 74–81</option>'
        template=template.replace(part,part+f'<option value="{new}">Phases 82–86</option>')
    js=js.replace("phase==74?'74–81':phase","phase==74?'74–81':phase==82?'82–86':phase")
    template=re.sub(r'<p class="lede">.*?</p>',lambda _:'<p class="lede">'+esc(results9.lead())+'</p>',template,count=1)
    g,h=results9.per('F'),results9.per('G')
    recent9=f'''<div class="label" style="margin-top:22px">Milestone 9 · Independent evaluation · F pretrained and G random-initialized</div>
<div class="metrics">
<div><strong>{g[0]:.2f} vs {h[0]:.2f}</strong><b>Strict successes</b>Per 100 selected edits</div>
<div><strong>{g[1]:.2f} vs {h[1]:.2f}</strong><b>Harmful edits</b>At least one nearby loss per 100 selected edits</div>
<div><strong>{results9.replay()} / 240</strong><b>Exact replays</b>Scores and update summaries after reload</div>
</div>'''
    template=template.replace(recent8,recent9+fold('Milestone 8 · Generation supervision',recent8))
    css+='\n#m9 .scroll, #p86 .scroll{overflow-wrap:anywhere}'

payload=jsontext(dict(readers=readers,traces=traces,names={n:p.name for n,p in paths.items()},ledger=ledger))
doc=template
for key,value in dict(css=css,nav=nav,options=options,sections=''.join(sections),count=f'{len(ledger):,}',js=js,payload=payload).items():
    doc=doc.replace('@@'+key+'@@',value)
def validate(doc):
    raw=re.findall('src="data:image/png;base64,([^"]+)"',doc)
    expected=[digest(base64.b64decode(''.join(o['data']['image/png']))) for _,cells in sorted(books.items()) for c in cells for o in c.get('outputs',[]) if 'image/png' in o.get('data',{})]
    expected+=more_hashes
    assert [digest(base64.b64decode(v,validate=True)) for v in raw]==expected
    for address in re.findall(r'href="([^"]+)"',doc+str(readers)+str(traces)):
        if address.startswith(('http:','https:','#')):continue
        assert Path(unquote(html.unescape(address))).exists(),address
if __name__=='__main__':
    validate(doc)
    previous=REPORT.read_text() if REPORT.exists() else ''
    if '--check' in sys.argv:
        if doc!=previous:raise SystemExit('Report differs from the current archive. Review the inputs and rebuild.')
    elif previous!=doc:
        REPORT.write_text(doc)
    print(f'{REPORT} · {len(doc.encode()):,} bytes · {len(ledger)} evidence files · {len(traces)} traces · {49+len(more_hashes)} PNGs in order · verified saved outcomes')

