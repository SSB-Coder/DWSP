"""Typeset the camera-ready anonymous DWSP manuscript. No network or GPU calls."""
import sys,io,base64,json,subprocess,os,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PDF=ROOT/'output/pdf/DWSP_paper.pdf'

def measurements():
    import milestone9_results as r
    import master_notebook as mn
    import numpy as np
    r.setup()
    if '--preview' in sys.argv:
        book=mn.extended(mn.read(mn.MASTER),9,'milestone-09','Does decision-head pretraining improve weight editing?',r.make_cells())
    else:book=mn.read(mn.MASTER)
    r.verify_section(book)
    figs={c['metadata']['dwsp_m9_kind']:''.join(c['outputs'][1]['data']['image/png']) for c in book['cells'] if c['metadata'].get('dwsp_milestone')==9 and c['metadata'].get('dwsp_m9_kind') in ['83','84','86']}
    assert len(figs)==3
    cf=[]
    for k in r.names:
        a=r.avg(k)
        cf.append([k,*[f'{v:.2f}' for v in r.per(k)],*[f'{100*v:.1f}' for v in a.mean(0)[4:]],*[f'{v:.3f}' for v in r.pred(k)[:2]]])
    seed=[[str(s),*[int(r.values(k+str(s))[:,col].sum()) for col in [1,2] for k in 'FG']] for s in r.seeds]
    free=[[k,*[f'{v:.1f}' for v in r.total(k,'free')[:3]],*[f'{v/8:.1f}' for v in r.total(k,'forced')[1:3]]] for k in r.names]
    matched=[]
    for k in ['',*r.names,*r.methods]:
        v=r.matched(k).mean(0)
        matched.append([r.labels[k] if k in r.methods else k or 'Original',*[f'{100*v[i]:.1f}' for i in [0,1,3,4,5,6]],*([f'{v:.2f}' for v in r.magnitude(k)] if k else ['0','0'])])
    compare=[[r.labels[k],*[r.ci(x) for x in r.comparator_gap(k)],f"{np.median([c['events'][k]['fit_apply_seconds'] for c in r.basecases]):.2f}"] for k in r.methods]
    gen=[];transfer=[];retention=[]
    for k in ['',*r.names]:
        gen.append([k or 'Original',*map(int,r.open_metrics(k)[:6])])
        if k:
            a=r.avg(k,z=True)
            transfer.append([k,*[f'{v:.2f}' for v in a.sum(0)[1:4]],*[f'{v*100:.1f}' for v in a.mean(0)[4:7]],*r.genhits(k)[3:]])
        t=r.general(k)
        retention.append([k or 'Original',t[0],f'{t[1]:+.2f}',*t[2:],r.boolacc(k),f'{r.boolacc(k)/32.7:.2f}'])
    ends=[t for t in r.log if 'end' in t]
    a=r.avg('F','base')
    return dict(mqbase=r.genhits(None)[3:],figs=figs,headline=r.headline(),cf=cf,seed=seed,free=free,matched=matched,compare=compare,gen=gen,transfer=transfer,retention=retention,
      example=r.spec['cf'][0],gap=[r.ci(q) for q in r.gaps('F','G')],secondary=[r.ci(r.gaps(a,b)[0]) for a,b in ('FE','EA')],
      mde=round(r.power()[1],2),train=r.fits[0]['M']['trainable'],core=r.fits[0]['M']['head'],
      hours=round(sum(t['seconds'] for t in ends)/3600,2),peak=max(t['peak'] for t in ends),rests=sum(t['rests'] for t in ends),cool=round(sum(t['cool'] for t in ends)/60,1),
      gpu=max(r.read(t['end']+'.done')['peak'] for t in ends if t['exit']==0),writes=round(sum(t['writes'] for t in ends)/2**20,2),
      layers=[r.changes(k) for k in r.names],base=[round(100*v,1) for v in a.mean(0)[4:]],fast=sum(t['fast'] for t in r.cf),
      hashes=[(q,r.sha(r.P/q)) for q in ['protocol.json','freeze9.done','evaluate9.done','baselines9.done','replay9.done']],
      hit=len(r.read('transfer_check9.done')['hits']),joint=sum(all(t['matched']) for t in r.read('transfer_check9.done')['hits']),
      agree=[sum(a[1] for a in r.rebuild() if a[0][0]==k) for k in r.names],lock=r.lock['final_hash'],replay=r.replay(),verdict=r.verdict(),fail=[t['end'] for t in ends if t['exit']])

def paper(d):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics as fm
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Paragraph
    from reportlab.lib.styles import ParagraphStyle
    for family,key in [('Serif','S'),('Sans','A')]:
        for style,suffix in [('Regular',''),('Bold','B'),('Italic','I'),('BoldItalic','BI')]:
            fm.registerFont(TTFont(key+suffix,f'/usr/share/fonts/liberation-{family.lower()}-fonts/Liberation{family}-{style}.ttf'))
        fm.registerFontFamily(key,normal=key,bold=key+'B',italic=key+'I',boldItalic=key+'BI')
    buf=io.BytesIO()
    c=Canvas(buf,pagesize=A4,invariant=1,pageCompression=1)
    c.setTitle('Does decision-head pretraining improve weight editing?')
    c.setAuthor('Anonymous authors')
    W,H=A4;left=49;width=W-2*left;top=0;number=0
    ink='#112c42';teal='#006b66';light='#edf5f5';muted='#415769';white='#ffffff'
    def label(x,y,t,font='A',size=9,col=ink,align='left'):
        c.setFillColor(HexColor(col));c.setFont(font,size)
        getattr(c,{'left':'drawString','right':'drawRightString','center':'drawCentredString'}[align])(x,y,str(t))
    def line(y,color='#b4c8ce'):
        c.setStrokeColor(HexColor(color));c.setLineWidth(.65);c.line(left,y,W-left,y)
    def p(s,face='S',size=11.3,lead=15.1,gap=8,col=ink):
        nonlocal top
        content=Paragraph(s,ParagraphStyle('txt',fontName=face,fontSize=size,leading=lead,textColor=HexColor(col),splitLongWords=False))
        w,h=content.wrap(width,900)
        content.drawOn(c,left,top-h)
        top-=h+gap
    def sub(s):
        nonlocal top
        top-=4;p(s,'AB',12.2,15,4,teal)
    def begin(section,title):
        nonlocal top,number
        if number:finish()
        number+=1
        c.bookmarkPage(str(number));c.addOutlineEntry(title,str(number))
        label(left,H-36,'DWSP    /    WEIGHT-SPACE PROGRAMMING','AB',8.6,teal)
        label(W-left,H-36,section.upper(),'AB',8.6,muted,'right')
        line(H-46);top=H-64
        p(title,'SB',22 if number!=1 else 28,26 if number!=1 else 32,12)
    def finish():
        print('Page',number,'bottom',round(top,1),file=sys.stderr)
        assert top>48,(number,top)
        line(43);label(left,27,'Anonymous manuscript     /     Decision models for factual editing','A',8.5,muted)
        label(W-left,27,f'{number:02d}','AB',9,teal,'right')
        c.showPage()
    def table(title,cols,rows,widths=None):
        nonlocal top
        if title:p(title,'AB',10,13,5,teal)
        if widths is None:widths=[1]*len(cols)
        widths=[w*width/sum(widths) for w in widths]
        for j,row in enumerate([cols,*rows]):
            top-=18
            c.setFillColor(HexColor(ink if j==0 else light if j%2 else white))
            c.rect(left,top,width,18,fill=1,stroke=0)
            x=left
            for i,(v,w) in enumerate(zip(row,widths,strict=True)):
                f='AB' if j==0 or i==0 else 'A'
                fs=min(9.2,(w-10)/max(.001,fm.stringWidth(str(v),f,1)))
                assert fs>=7.6,(v,w,fs)
                label(x+5 if not i else x+w-5,top+5.6,v,f,fs,white if not j else ink,'right' if i else 'left')
                x+=w
        line(top);top-=10
    def figure(k,caption,scale=1):
        nonlocal top
        img=ImageReader(io.BytesIO(base64.b64decode(d['figs'][str(k)])))
        a,b=img.getSize();w=width*scale;h=w*b/a
        top-=h;c.drawImage(img,(W-w)/2,top,width=w,height=h,mask='auto')
        top-=2;p(caption,'A',9.3,12,10,muted)
    F,G=d['cf'][2:];f=d['gen'][3];g=d['gen'][4]
    begin('Research article','Does decision-head pretraining improve weight editing?')
    p('A paired evaluation of d1-Omni controllers on Qwen3.5-2B-Base','A',14,18,8,teal)
    p('Anonymous authors    /    Experimental study    /    December 2026','A',9.7,13,16,muted)
    sub('Abstract')
    p('A language model can prefer a requested answer over its previous answer while still generating something else. We study both outcomes when a decision model controls temporary changes to another model. We compare a pretrained decision head with a matched, randomly initialized head adapted under the same training procedure. '+d['headline']+f' On 100 forced edits, F passed the strict preference test in {f[1]} cases, but none also newly generated both requested prefixes. We also evaluate conventional editors on a common subset and check transfer, locality and replay. Our findings concern an adapted decision head in a constrained editor. They do not establish general improvement of the underlying language model.')
    sub('1   Question and contribution')
    p('Suppose an editor is asked to replace a city associated with a person. Changing the preferred city on the original prompt is only one part of the task. Does the change carry to a different wording? Can the model still distinguish the cities associated with other people? Would it supply the requested city without seeing answer options? Each of these tests can give a different verdict on the same weight update.')
    p('We treat weight-space programming as a controller selecting parameters of an update to a target network. A single pass of a decision head processes the request and layer measurements. Learned outcome predictors refine the controls. A deterministic procedure then constructs the weight change. This separation makes it possible to test what the pretrained decision head contributes while keeping the execution rule fixed.')
    sub('1.1   Relation to model editing')
    p('ROME studies rank-one updates to feed-forward associations [1]. MEMIT distributes writes across layers [2]. MEND learns to transform gradient information into edits [3]. We instead learn how to rank requests and control a sparse update assembled from measurements of the target. The design also uses low-rank adaptation [4]. Evaluating the head against a trained control distinguishes the effect of its initialization from the ability of the complete pipeline to edit.')
    p('The main endpoint is strict success under a fixed budget. We report harm separately, since a favorable success count alone can conceal many damaged neighbors. We make the case records, generation strings, decisions and failed earlier attempts inspectable in the accompanying research record.','S',11.3,15.1,6)
    begin('Methods','2   From a request to a weight change')
    sub('2.1   Frozen target and controller inputs')
    p('We use the text pathway of Qwen3.5-2B-Base in BF16 [5] and the native d1-Omni-600M decision architecture [6]. Each request specifies a subject, relation, prompt, prior completion and requested completion. The frozen d1 encoder provides four 1,024-dimensional representations for the request, relation, original association and proposed answer. All arms receive the same representations.')
    p('For each of 24 target layers, the editor measures inputs and output gradients of the MLP down projection at the subject and end of the prompt. The scalar differentiated is the mean log probability of the requested completion. On CounterFact it uses the source and one visible paraphrase, with two visible neighbors as references. The hidden paraphrase and eight test neighbors never enter the decision. For transfer, missing fitting paraphrases reuse source signals.')
    p('The target generates up to four tokens to form an unedited trace. The controller receives 52 derived measurements, 192 trace features and 192 graph features per layer. Candidate channel groups exchange information with the four closest groups by activation and reference features at the next layer. These edges describe feature similarity. They need not correspond to causal pathways.')
    sub('2.2   Learned choice and constrained execution')
    p('The head reads four request markers and 24 projected layer markers. It proposes layer controls and forecasts success and harm. Group scores select 4 to 16 of 32 blocks of 192 inputs. The controller mixes signals from both positions and visible wordings. Let v be the resulting masked input, Z the two masked reference rows and u a normalized, signed power transform of the mixed gradient. The executor forms a unit key k and updates a single down projection W.')
    p('<b>k</b> = normalize(v - Z<super>T</super>(ZZ<super>T</super> + 0.025 I)<super>-1</super>Zv) &nbsp;&nbsp;&nbsp;&nbsp; <b>W*</b> = BF16(W + BF16(s u k<super>T</super>))','S',13,18,9,teal)
    p('Strength s equals the Frobenius norm of W times (0.009 + 0.045 sigmoid(1.3 a)), where a is the predicted strength control. Actual changed entries and update norms are measured after BF16 rounding. Each intervention restores the original matrix and checks its bits. No edit accumulates into the next case.')
    sub('2.3   Decision score')
    p('The core score is twice the probability of strict success minus 1.35 times the probability of any damage and 2.04 times the expected fraction lost, plus 0.08 times the native score. F and G also use source, paraphrase, joint generation and generated-loss forecasts with weights 0.65, 0.65, 1.5 and -0.8. Two gradient steps revise the predicted controls using the learned score. A revision must improve predicted utility. No test edit outcome is used to choose the action.')
    sub('2.4   Outcome supervision')
    p('A 64-unit hidden layer predicts residual corrections to five logits for source, paraphrase, harm, fraction lost and strict success. Its inputs include the head state, proposed support, controls and masked group measurements. The loss combines binary cross-entropy with a within-request ranking penalty. Further training uses three strengths of a common edit. It penalizes drift from the earlier predictions and, for F and G, adds four generation labels. The joint generation forecast differs from the stricter joint metric in Section 6.')
    begin('Study design','3   Training and independent evaluation')
    sub('3.1   Four frozen recipes')
    table('Table 1. Controller differences. Each row uses the same encoder and executor.',['Arm','Head initialization','Strength pairs','Calibration','Text objective'],[['A','Pretrained','No','No','No'],['E','Pretrained','Yes','Yes','No'],['F','Pretrained','Yes','Yes','Yes'],['G','Random','Yes','Yes','Yes']],[.6,1.7,1.3,1.1,1.3])
    p(f"Development used 400 earlier CounterFact subjects plus 20 reversed requests. We trained adapters and projections for eight epochs, then obtained online feedback on 256 training subjects per head and seed. The main policy had {d['train']:,} trainable parameters, including {d['core']:,} in the head. The base head weights were largely frozen. G adapts the same components on a random initialization. Its encoder remains pretrained.")
    p('The outcome network trained for 16 epochs. E, F and G received 12 further epochs on 160 training requests with three measured strengths each. F and G used prefix matches from actual greedy answers. The two heads shared a pool of training experiences. The F versus G contrast therefore tests initialization under shared supervision, not the independent origin of all policy knowledge.')
    p('We fit ridge-regularized logistic maps to strict, harm and lost-fraction probabilities on 40 validation subjects. E, F and G adjust the ranking score for calibrated probabilities and penalize uncertainty. A separate 40 subjects plus 20 reversed examples set optional cutoffs. We saved all ranks and actions before measuring test edits.')
    sub('3.2   Eligibility and scoring')
    p('With sampling seed 820086 we excluded previously used subject strings after case and whitespace normalization, rejected ambiguous first tokens and token-boundary failures, and required an initially unsuccessful source and disjoint visible and hidden prompts. This is a filtered sample of CounterFact [1]. Skips retain their original outcomes.')
    p('A positive margin means higher mean token log probability for the designated completion than the foil. Strict success requires the source to favor the requested target, a held-out rephrase to newly favor it and all previously positive preferences among eight hidden neighbors to survive. We also measure eight prefixed neighbors following CounterFact+ [7]. Two individually screened failures (10840 and 11429) favored the target when rescored in the joint batch. Both were positive on the hidden rephrase before editing, precluding strict success. We kept both.')
    sub('3.3   Prespecified inference')
    p(f"The earlier 400 cases gave a paired standard deviation of 41.55 points after scaling to 100 selected edits. At two-sided alpha 0.05 and 80% power, the normal approximation requires 543 subjects for a five-point effect. At 800 it implies {d['mde']:.2f} points. We averaged seeds 2101, 2107 and 2111 within each subject and resampled those 800 paired differences 20,000 times. The percentile interval conditions on fixed ranks and seeds. Only F minus G strict success is confirmatory.")
    begin('Results  /  CounterFact','4   Does the pretrained head help?')
    p(d['headline'])
    figure(83,'<b>Figure 1.</b> Bars give the mean per 100 selected edits. Dots show each seed. A strict success requires preserving all previously positive nearby preferences. Harm counts any loss.')
    table('Table 2. Selected policies on the independent panel. Strict, harm and lost are counts per 100 edits.',['Arm','Strict','Harm','Lost','Source','Hidden','Nearby','CF+','AUC S','AUC H'],d['cf'],[.72,.85,.85,.8,1,1,1,.8,.94,.94])
    p(f"Strict, harm and lost preferences are per 100 selected edits. The last can exceed 100. Source, hidden, nearby and CF+ percentages include all 800 requests. The corresponding unedited percentages were {', '.join(map(str,d['base']))}. AUC measures discrimination for strict success (S) and harm (H) on all forced edits.",'A',9.4,12,9,muted)
    table('Table 3. Paired counts out of 400 selections per policy, by training seed.',['Seed','F strict','G strict','F harmful','G harmful'],d['seed'])
    p(f"Seed 2111 accounted for 26 of the 30 additional strict successes. A had the most successes and E the fewest harmful edits on average. The F minus G contrast in harmful edits was {d['gap'][1]} per 100, with the 95% interval in brackets. For lost preferences the difference was {d['gap'][2]}. The descriptive strict contrasts were {d['secondary'][0]} for F minus E and {d['secondary'][1]} for E minus A. These secondary intervals have no multiplicity adjustment.")
    begin('Results  /  Matched methods','5   How do conventional updates compare?')
    p('The protocol sampled 200 of the 800 subjects before scoring. We forced every editor to attempt all 200, including proposals a policy would skip. The same 18 prompts and original scores anchor every comparison. Controller rates average seeds. Each conventional method ran once per subject.')
    figure(84,'<b>Figure 2.</b> Strict success and harm on identical forced requests. Axes use separate ranges. Rank-one and distributed denote local adaptations.',.90)
    table('Table 4. Forced updates on the common panel. L2 and changed entries are means per request.',['Method','Strict','Harm','Source','Hidden','Nearby','CF+','L2','M entries'],d['matched'],[1.55,.8,.8,.95,.95,1,.8,.85,1.1])
    p('Fine-tuning uses six normalized gradient updates of length 0.25 to the BF16 layer-18 down projection. Rank-four LoRA takes six AdamW steps at learning rate 0.008. Both alternate the source with a visible paraphrase. The fitted rank-one method optimizes a residual for seven Adam steps with local guards at layer 18. The distributed version shares this vector equally over layers 14, 16 and 18, recomputing each key.')
    p('Distributed editing had more strict successes than F (33.5% vs 19.0%) and more harm (53.0% vs 23.2%). These adaptations omit the full ROME covariance procedure and MEMIT mass-edit solve. The gradient settings overrode nearby preferences on 197 of 200 cases each.','S',11.1,14.6)
    begin('Results  /  Generalization','6   Preferences, answers and transfer')
    sub('6.1   Does the target appear in free generation?')
    p('We generated up to 12 tokens greedily on 100 presampled CounterFact cases with seed 2101. Matching ignores leading whitespace and case and requires a word boundary after the target. A joint success requires both prefixes together for the first time and strict preference success. Prefix matching cannot judge the rest of the text.')
    table('Table 5. Forced generation. Lost counts previously correct generated neighbors lost out of 200 prompts.',['Arm','Strict','Source','Hidden','Both','New joint','Lost'],d['gen'])
    p(f"F passed the strict preference test on {f[1]} requests. Its only pair of generated target prefixes came from a different request. G met both criteria once. A target can outrank a named alternative while another completion remains more likely.")
    sub('6.2   Transfer beyond CounterFact')
    p('The zsRE evaluation uses the MEND-format data [3,8] with a fresh 200 subjects. Each policy selects 100. We require exact teacher-forced token accuracy on the source and a newly complete held-out paraphrase, with no previously correct locality token lost. MQuAKE [9] uses a separate 50 single-rewrite cases, three multi-hop questions each and accepted answer aliases. Its generation uses the first seed with all proposals forced.')
    table('Table 6. zsRE means per 100 selected edits and MQuAKE counts.',['Arm','Strict','Harm','Lost','Source','Hidden','Local','Any / 50','Hits / 150'],d['transfer'],[.74,.84,.82,.8,.95,.92,.86,1,1.13])
    p(f"Source, hidden and locality columns are mean token percentages across all 200 zsRE requests including skips. Only G (seed 2111, case 12407) recorded a selected strict zsRE hit. Both answers began with the target after replay, but one degenerated into repetition. This conditional check cannot estimate overall generation quality. Neither the original nor the edited models matched a multi-hop target on this subset.")
    sub('6.3   Reading a successful edit')
    p('Case 15090 asked for a counterfactual developer of Adobe Media Player. After changing layer 23, A and E passed the combined metric, yet the source completion repeated "Sega" twelve times. In case 4795, F produced "Shanghai" on both prompts after editing layer 22. Its hidden margin tied at zero and one neighbor was lost. These examples expose two limits of prefix scores. Repetition can pass, and a matching answer can coexist with collateral damage.')
    begin('Results  /  Behavior','7   Selection, retention and layer choice')
    table('Table 7. The validation cutoff can abstain freely. Forced rates use all 800 requests.',['Arm','Cutoff edits','Strict count','Harm count','Forced strict %','Forced harm %'],d['free'],[.6,1.1,1.12,1.12,1.44,1.44])
    p('The cutoff maximizes a reward on 60 validation examples. F achieved 17.58 strict successes per 100 forced edits versus 16.75 when selecting half. Its strict forecast AUC was 0.493, near chance. Producing some good updates did not guarantee that F could identify them in advance.')
    figure(86,'<b>Figure 3.</b> Numbers count selected edits. Layer choice alone does not identify a storage site. Each assignment depends on the scoring objective, available actions and training examples.',.96)
    sub('7.1   What happened to other capabilities?')
    table('Table 8. MMLU-Pro responses and BoolQ validation. Changes are relative to the original model.',['Arm','Right / 420','Change (pp)','Lost','Gained','Unique lost','BoolQ right','BoolQ %'],d['retention'],[.94,1.1,1.14,.73,.86,1.07,1.1,.87])
    p('On MMLU-Pro [10], Qwen chooses among answer letters for ten questions in each of 14 categories under three first-seed patches. The 420 responses reuse 140 questions. Unique lost counts questions lost at least once. Three patches provide limited evidence of general retention.')
    p('BoolQ [11] instead measures d1 on all 3,270 validation items. A, E and F share the same adapted head. G uses a separately adapted random-initialized head. Each result measures a d1 classifier, not a Qwen patch. These local scoring protocols cannot be compared directly to published leaderboard values.')
    begin('Discussion','8   Interpretation and limitations')
    sub('8.1   Architecture and conventional editors')
    p(d['verdict']+' The estimate compares a specific initialization under adaptation with an otherwise matched control. Both arms use the d1 encoder and both have access to numerical predictors and target gradients. A gain would concern this combination. A null finding would leave open the value of the shared encoder and other ways of training a decision model.')
    table('Table 9. Forced F minus comparator in points with descriptive paired 95% intervals.',['Comparator','Strict','Harmful','Fit + apply (s)'],d['compare'],[1.12,1.83,1.83,1.18])
    p('Positive strict values favor F. Positive harm values favor the comparator. Intervals resample the same 200 subjects, holding controllers and ranks fixed. Timings are median wall seconds for the comparator including thermal holds and excluding scoring. Distributed editing includes its shared fit. No inference about end-to-end speed follows from these times.')
    sub('8.2   What the system actually learned')
    p(f"F used {d['layers'][2][4]} distinct layers over its 2,400 CounterFact proposals. Its selected patches changed an average of {d['layers'][2][6]} million entries, with mean update norm {d['layers'][2][5]}. This is structured control over a real matrix. The system cannot choose arbitrary weights or directly emit a complete new model. The action space, gradient construction and reward define what it can learn.")
    p('The development record spans eight earlier milestones. Repeated experiments informed the final recipes. Reusing the training pool makes the independent panel an evaluation of a fixed procedure rather than a new training population. The subject split removes exact normalized strings. Aliases, relation templates, shared neighbors and overlap with pretraining can remain. Relations can correlate outcomes across subjects, which a subject bootstrap may understate.')
    sub('8.3   Scope and responsible use')
    p('The study concerns one target, local metrics, a filtered distribution of difficult requests and three training seeds. It does not measure cumulative interference, durability, unrestricted prompting or factual truth. CounterFact deliberately requests false associations. Matching one is a test of control and can reduce factual accuracy. All interventions were temporary. Generated examples are experimental evidence, never factual advice.')
    sub('8.4   Conclusion')
    p(f"The strict difference was +2.50 points (95% interval -0.17 to +5.25) for F minus G. F caused less harm than the distributed editor on the matched panel but achieved fewer strict successes. Its advantage over G at equal coverage remains uncertain. Generated answers and transfer constrain the practical value of these preference changes.")
    begin('Reproducibility','9   Audit trail and research record')
    sub('9.1   Execution and verification')
    p(f"One NVIDIA RTX 3050 Laptop GPU ran sequential workers with PyTorch 2.14.1+cu130. The 5 GiB cgroup disallowed worker swap. The guard paced at 73 °C, paused at 78 °C, resumed at 69 °C and would abort at 80 °C. Logged stages totaled {d['hours']} hours, including {d['rests']} thermal holds ({d['cool']} minutes). Peak sampled temperature was {d['peak']} °C and the largest reported PyTorch allocation was {d['gpu']:,} MiB. Sampled worker writes totaled {d['writes']} MiB, excluding publication and other processes.")
    p(f"A guarded scoring path handled {d['fast']} of 800 cases after agreement with the reference batch on the original and first patch. A separate load using standard scoring reproduced the initial and edited scores and update summaries in {d['replay']} of 240 checks. The checks sample every 50th subject across 1,000 scored requests. Rebuilding the earlier recipe gave the same validation layer in {d['agree'][2]} of 300 paired F proposals and {d['agree'][3]} of 300 G proposals. Training did not reproduce bit for bit. Replay assesses a different property of locked actions.")
    p('The project README gives the run order and data dependencies. In the project environment, run <b>python -B milestone9_results.py --check</b> to verify the evidence and <b>python -B master_notebook.py --check</b> to verify the sealed history. The offline reader reconstructs rankings from the saved controls and recomputes scores without running the models. Figures use the original PNG outputs of phases 83, 84 and 86.')
    p('Model revisions recorded in the project are Qwen b1485b2fa6dfa1287294f269f5fb618e03d52d7c and LiquidAI 414f8d6438174f5b2133a9c21a478fc42625e308. The decision lock and full file digests reside under runs/milestone9. The protocol is a local timestamped commitment. No external registration or replication is claimed.','A',9.4,12.3,9,muted)
    p('Training seed 2107 used the original pacing guard. For 2111 and subsequent stages, the guard used shorter bursts with unchanged thresholds. The first two training stages took 22.95 and 24.61 minutes, including 76 and 15 full stops. Different seeds and ambient conditions prevent a causal comparison of runtime.','A',9.4,12.3,9,muted)
    sub('References')
    refs=[
        ('K. Meng et al. (2022). Locating and Editing Factual Associations in GPT.','https://arxiv.org/abs/2202.05262'),
        ('K. Meng et al. (2023). Mass-Editing Memory in a Transformer.','https://arxiv.org/abs/2210.07229'),
        ('E. Mitchell et al. (2022). Fast Model Editing at Scale.','https://arxiv.org/abs/2110.11309'),
        ('E. J. Hu et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models.','https://arxiv.org/abs/2106.09685'),
        ('Qwen Team. Qwen3.5-2B-Base. Model card and checkpoint.','https://huggingface.co/Qwen/Qwen3.5-2B-Base'),
        ('Liquid AI. d1-omni-600M. Model card and checkpoint.','https://huggingface.co/LiquidAI/d1-omni-600M'),
        ('J. Hoelscher-Obermaier et al. (2023). Detecting Edit Failures in Large Language Models: An Improved Specificity Benchmark.','https://aclanthology.org/2023.findings-acl.733/'),
        ('O. Levy et al. (2017). Zero-Shot Relation Extraction via Reading Comprehension.','https://aclanthology.org/K17-1034/'),
        ('Z. Zhong et al. (2023). MQuAKE: Assessing Knowledge Editing in Language Models via Multi-Hop Questions.','https://arxiv.org/abs/2305.14795'),
        ('Y. Wang et al. (2024). MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark.','https://arxiv.org/abs/2406.01574'),
        ('C. Clark et al. (2019). BoolQ: Exploring the Surprising Difficulty of Natural Yes/No Questions.','https://arxiv.org/abs/1905.10044')]
    for j,(t,url) in enumerate(refs,1):
        p(f'<b>[{j}]</b> &nbsp; <link href="{url}" color="{teal}">{t}</link> &nbsp; {url.split("/")[-1] or url.split("/")[-2]}','A',9.55,12.6,5)
    finish();c.save()
    return buf.getvalue()

if __name__=='__main__':
    if '--data' in sys.argv:
        print(json.dumps(measurements()))
    else:
        data=json.loads(subprocess.check_output([str(ROOT/'.venv/bin/python'),'-B',__file__,'--data',*sys.argv[1:]],cwd=ROOT))
        content=paper(data)
        from pypdf import PdfReader
        doc=PdfReader(io.BytesIO(content))
        links={str(a.get_object()['/A']['/URI']) for q in doc.pages for a in q.get('/Annots',[])}
        print('Distinct URLs',len(links),file=sys.stderr)
        assert len(doc.pages)==9 and len(links)==11 and all(v.startswith('https://') for v in links)
        assert all(q.extract_text().strip() for q in doc.pages)
        if '--preview' in sys.argv:
            sys.stdout.buffer.write(content)
        elif '--check' in sys.argv:
            assert PDF.read_bytes()==content
        else:
            PDF.parent.mkdir(parents=True,exist_ok=True)
            if not PDF.exists() or PDF.read_bytes()!=content:PDF.write_bytes(content)
        print('Paper SHA-256',hashlib.sha256(content).hexdigest(),file=sys.stderr)
