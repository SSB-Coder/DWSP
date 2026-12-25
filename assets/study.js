'use strict';
const historyData={
 "1": {
  "name": "First edits",
  "summary": "We started with planted faults and later used CounterFact requests. The controller initially skipped all 12 pilot requests. By phase 17 it chose the layer and update controls.",
  "items": [
   {
    "n": "01",
    "title": "First pilot",
    "intro": "A planted fault reduced Qwen’s held-out preferences from 8/8 to 7/8. The Q8 d1-Omni controller chose to skip. The score stayed at 7/8. In a separate 12-case CounterFact pilot it skipped every case again.",
    "pics": [
     "history/figures/01-1.png",
     "history/figures/01-2.png",
     "history/figures/01-3.png"
    ],
    "path": "history/phase-01.md"
   },
   {
    "n": "02",
    "title": "Ranked evidence",
    "intro": "The second prompt exposed ranked weight evidence. Even with a visible gap between candidates, the controller abstained again. The original behavior chart is identical to Phase 1 because the measured scores were the same.",
    "pics": [
     "history/figures/02-1.png"
    ],
    "path": "history/phase-02.md"
   },
   {
    "n": "03",
    "title": "Causal evidence",
    "intro": "The controller saw the effects of temporary interventions. It zeroed all 6,144 entries in row 282 at layer 2. The planted fault was row 740 at layer 10. The edit recovered just 2.8% of the lost answer margin. The held-out count stayed at 7/8. The choice shows what the model did. Its internal reason for favoring layer 2 remains unknown.",
    "pics": [
     "history/figures/03-1.png",
     "history/figures/03-2.png"
    ],
    "path": "history/phase-03.md"
   },
   {
    "n": "04",
    "title": "Compact prompts",
    "intro": "Two trials used shorter evidence descriptions, neutral option labels and scores averaged across four orderings. Both returned to 8/8 on held-out prompts. Both changed the wrong row. The answer margin recovered only 2.1% in one trial and moved another 1.3% away from baseline in the other. Counting preferred answers alone hid this difference.",
    "pics": [
     "history/figures/04-1.png",
     "history/figures/04-2.png",
     "history/figures/04-3.png",
     "history/figures/04-4.png"
    ],
    "path": "history/phase-04.md"
   },
   {
    "n": "05",
    "title": "Measured effects",
    "intro": "With measured behavior for candidate interventions, the controller located three planted faults. In the first trial, multiplying row 740 by 1/128 reversed the corruption and restored the original margin. The fourth trial missed row 1123 at layer 13. These small, constructed tests establish that the measured evidence can be useful. The search had already tried the edits for the controller.",
    "pics": [
     "history/figures/05-1.png",
     "history/figures/05-2.png",
     "history/figures/05-3.png",
     "history/figures/05-4.png",
     "history/figures/05-5.png",
     "history/figures/05-6.png",
     "history/figures/05-7.png",
     "history/figures/05-8.png"
    ],
    "path": "history/phase-05.md"
   },
   {
    "n": "06",
    "title": "Repair data",
    "intro": "Temporary Qwen interventions supplied examples of what each option would do. Each case had eight trials. Separate evaluation prompts measured behavior beyond the prompts shown to the controller. The independent unit here is a case. Eight outcomes on one case share the same starting state.",
    "pics": [],
    "path": "history/phase-06.md"
   },
   {
    "n": "07",
    "title": "First training",
    "intro": "Training updated 1,052,673 parameters of the native scorer while keeping the backbone frozen. On 12 held-out cases, the learned scores changed without changing the winners. The controller selected the right row on 4 of 9 faults, chose the exact inverse on none and left none of three clean cases alone. Margin recovery was 44.6% against 75% for the measured rule.",
    "pics": [
     "history/figures/07-1.png",
     "history/figures/07-2.png"
    ],
    "path": "history/phase-07.md"
   },
   {
    "n": "08",
    "title": "Varied data",
    "intro": "The next collection added clean inputs and faults for which none of the six tested edits helped. Those cases gave skipping a positive training target. A useful decision now required both finding a repair and recognizing when the available actions would fail.",
    "pics": [],
    "path": "history/phase-08.md"
   },
   {
    "n": "09",
    "title": "Retraining",
    "intro": "Correct decisions rose from 9/20 to 12/20. The retrained policy skipped all 20 cases, correctly leaving five clean cases and seven cases without a useful edit alone. Repairs fell from 1/8 to 0/8. From this point on, the evaluation separates how often a controller acts from what its edits achieve.",
    "pics": [
     "history/figures/09-1.png",
     "history/figures/09-2.png"
    ],
    "path": "history/phase-09.md"
   },
   {
    "n": "10",
    "title": "CounterFact data",
    "intro": "For each published CounterFact subject, the editor fitted six rank-one proposals. The controller could also skip. Preparation used the original prompt, one practice paraphrase and two visible neighbors. One more paraphrase and eight additional neighbors stayed hidden for evaluation. This changed the task from finding a known inverse to satisfying a new answer preference.",
    "pics": [],
    "path": "history/phase-10.md"
   },
   {
    "n": "11",
    "title": "Probe assistance",
    "intro": "On 24 fresh subjects, the newly trained controller by itself skipped every edit. A check using measured responses on visible prompts produced 8 strict successes with that scorer, compared with 6 for Q8 plus the check and 7 for the measured rule. Only 16 subjects had a strict option available.",
    "pics": [
     "history/figures/11-1.png",
     "history/figures/11-2.png",
     "history/figures/11-3.png"
    ],
    "path": "history/phase-11.md"
   },
   {
    "n": "12",
    "title": "Replay & transfer",
    "intro": "All 58 distinct selected edits reproduced on replay with zero recorded drift. The first two figures repeat the Phase 11 evidence. They represent the same subjects.",
    "pics": [
     "history/figures/12-1.png",
     "history/figures/12-2.png",
     "history/figures/12-3.png"
    ],
    "path": "history/phase-12.md"
   },
   {
    "n": "13",
    "title": "Independent choice",
    "intro": "On 24 new cases, the projected-input version used pre-edit information and chose 12 edits. Five worked strictly and seven lost at least one previously correct nearby answer. Neighbor accuracy fell from 77.6% to 70.8%. The measured-input variant made 11 edits with five successes and six harmful edits.",
    "pics": [
     "history/figures/13-1.png"
    ],
    "path": "history/phase-13.md"
   },
   {
    "n": "14",
    "title": "Damage prediction",
    "intro": "Training used 80 subjects and validation used 12. The test comprised 48 new subjects and 288 proposals. The side-effect score separated damaging from harmless proposals with AUROC 0.674. Its benefit score was near chance at 0.499.",
    "pics": [
     "history/figures/14-1.png",
     "history/figures/14-2.png",
     "history/figures/14-3.png"
    ],
    "path": "history/phase-14.md"
   },
   {
    "n": "15",
    "title": "Benefit prediction",
    "intro": "Four policy designs and a refit of A were compared on 200 new CounterFact subjects. Development used 400 training subjects, including 140 from earlier work, and 80 for validation. The project recorded 4,080 six-option proposals across these splits and evaluated each fitted version across three seeds. B added evidence about predicted gains, C separated rewrite and damage targets, and D trained by comparing proposals in pairs.",
    "pics": [
     "history/figures/15-1.png",
     "history/figures/15-2.png",
     "history/figures/15-3.png",
     "history/figures/15-4.png",
     "history/figures/15-5.png",
     "history/figures/15-6.png"
    ],
    "path": "history/phase-15.md"
   },
   {
    "n": "16",
    "title": "Generated edits",
    "intro": "A and B selected fitted candidates. C used alignment and a learned step size. D used a numerical generator. E added frozen d1 context and F added damage prediction. The new editors chose among 24 down-projection matrices and generated weighted combinations of activation and gradient vectors. Each policy selected 100 of 200 fresh subjects.",
    "pics": [
     "history/figures/16-1.png",
     "history/figures/16-2.png",
     "history/figures/16-3.png",
     "history/figures/16-4.png",
     "history/figures/16-5.png"
    ],
    "path": "history/phase-16.md"
   },
   {
    "n": "17",
    "title": "Direct control",
    "intro": "The redesign fed 36 measurements per layer and a request representation into d1’s two decision-transformer blocks. Its native scorer ranked 24 layers. A linear readout set eight input-group scores, direction controls and a continuous strength. A fixed executor formed the rank-one update using Qwen activations and gradients, reduced overlap with two visible references and suppressed two blocks of 768 inputs when gating was enabled.",
    "pics": [
     "history/figures/17-1.png",
     "history/figures/17-2.png",
     "history/figures/17-3.png"
    ],
    "path": "history/phase-17.md"
   },
   {
    "n": "18",
    "title": "Multiple layers",
    "intro": "H used the two highest-ranked layers and I used three. Both kept F’s selected subjects and total update norm budget. Strict successes rose from 15 to 18 and 20. Harmful edits rose from 17 to 25 and 36, and individual losses rose from 32 to 51 and 67.",
    "pics": [
     "history/figures/18-1.png"
    ],
    "path": "history/phase-18.md"
   },
   {
    "n": "19",
    "title": "Persistence",
    "intro": "The test applied precomputed patches in ten sequences of ten subjects per policy. F retained 13 of its 15 isolated successes. H retained 17 of 18. Other cases became successful in sequence, bringing the final counts to 19 and 21. The two policies lost 34 and 50 nearby prompts at the end.",
    "pics": [
     "history/figures/19-1.png",
     "history/figures/19-2.png"
    ],
    "path": "history/phase-19.md"
   }
  ]
 },
 "2": {
  "name": "Transfer and reliability",
  "summary": "Offline reward training reduced some losses on neighboring facts. The effect depended on the policy and needed a fresh test.",
  "items": [
   {
    "n": "20",
    "title": "Does pretrained d1 contribute?",
    "intro": "Question. Does the pretrained decision head help when request information and numerical evidence are held fixed?",
    "pics": [
     "history/figures/20-1.png"
    ],
    "path": "history/phase-20.md"
   },
   {
    "n": "21",
    "title": "What changes when d1 sees more evidence?",
    "intro": "We added 16 features to the 36 original measurements. Four contrast activation and gradient sensitivity with the subject’s layer average, four compare adjacent layers and eight measure overlap between activation and reference groups. The smaller feature set uses the same input projection with the added columns zeroed.",
    "pics": [
     "history/figures/21-1.png"
    ],
    "path": "history/phase-21.md"
   },
   {
    "n": "22",
    "title": "Can the controller predict consequences?",
    "intro": "The controller predicts five outcomes before editing. One temperature per checkpoint selected on validation cases rescales the logits. These predictions share the d1 representation with the layer ranker. Severity is the number of previously correct answers lost divided by eight.",
    "pics": [
     "history/figures/22-1.png"
    ],
    "path": "history/phase-22.md"
   },
   {
    "n": "23",
    "title": "Where did the controller actually write?",
    "intro": "The online policy could choose an up- or down-projection, one or two layers, a continuous strength and an input-retention fraction. The executor takes outer products of activation and gradient directions. It scales a two-layer proposal to the norm budget of the first layer. Each real BF16 edit was restored and checked bit for bit.",
    "pics": [
     "history/figures/23-1.png"
    ],
    "path": "history/phase-23.md"
   },
   {
    "n": "24",
    "title": "Does reinforcement improve the policy?",
    "intro": "We compared supervised training, offline reward-weighted updates, a stronger penalty on neighboring losses and online feedback. The offline approaches initialized from the same supervised model within each seed. Their four additional epochs used the logged outcomes. The online policy sampled one action on each of 64 training subjects per seed, observed the complete answer and neighborhood scores and updated after every action.",
    "pics": [
     "history/figures/24-1.png"
    ],
    "path": "history/phase-24.md"
   },
   {
    "n": "25",
    "title": "Does the change transfer?",
    "intro": "zsRE reserves a hidden rephrase and a locality question. A strict success requires exact teacher-forced target tokens on both wordings, a newly correct rephrasing and preservation of all previously correct locality tokens. The last three percentages include skips. We reused the source question when there was no practice paraphrase.",
    "pics": [
     "history/figures/25-1.png"
    ],
    "path": "history/phase-25.md"
   },
   {
    "n": "26",
    "title": "How do other editors compare?",
    "intro": "All editors received the same 24 randomly selected CounterFact subjects. We forced one action for each subject, including those a controller would normally skip. Each comparison starts from the original weights. The published approaches differ in their fitting cost and training needs.",
    "pics": [
     "history/figures/26-1.png"
    ],
    "path": "history/phase-26.md"
   },
   {
    "n": "27",
    "title": "How much confidence do we have?",
    "intro": "The 95% paired bootstrap resamples 200 subjects together across policies 5,000 times and holds the decisions fixed. We average within subject across the three trained seeds first. Intervals reflect subject variation, with no multiplicity correction. Seed rows expose training variation separately. Skipped subjects contribute zero edit events. A resample can contain a different number of selected cases.",
    "pics": [
     "history/figures/27-1.png"
    ],
    "path": "history/phase-27.md"
   }
  ]
 },
 "3": {
  "name": "Predicting outcomes",
  "summary": "Feedback exposed a tradeoff. A controller could protect more neighbors while succeeding on fewer requests. We began tracking these outcomes separately.",
  "items": [
   {
    "n": "28",
    "title": "Where did the earlier controller lose ground?",
    "intro": "We rechecked the earlier 200 CounterFact subjects using the frozen Milestone 2 decisions. The two controllers selected the same subject 193 times across seeds. The pretrained head won 32 strict successes on those shared selections and the random head won 38. For the remaining 107 selections per head the counts were 10 and 25. The table splits successes by shared and exclusive subjects. A and B here refer to their original Milestone 2 checkpoints.",
    "pics": [
     "history/figures/28-1.png"
    ],
    "path": "history/phase-28.md"
   },
   {
    "n": "29",
    "title": "What changes when strength alone varies?",
    "intro": "We added 2,000 real BF16 interventions on 100 earlier training subjects. Each subject received five groups of four trials. The same layer, matrix, gradient direction parameters and sparsity were retained within each group. The strength setting varied. One group used an up-projection. Four used down-projections covering early, middle and late layers. Every trial restored the original tensor exactly.",
    "pics": [
     "history/figures/29-1.png"
    ],
    "path": "history/phase-29.md"
   },
   {
    "n": "30",
    "title": "Does the request influence the decision?",
    "intro": "Versions E–H read four d1 representations of the request, subject and relation, original association and requested association.",
    "pics": [
     "history/figures/30-1.png"
    ],
    "path": "history/phase-30.md"
   },
   {
    "n": "31",
    "title": "Can d1 forecast a proposed edit?",
    "intro": "E predicts outcomes from the d1 layer representation. F–H also take the proposed action as input. The model forecasts source and rephrase wins, any damage, fraction of neighbors lost and strict success. It refines continuous parameters twice by following its predicted utility, with no trial edit on Qwen. Discrete layers and matrices come from the model. We recorded the initial and revised controls of the chosen layer.",
    "pics": [
     "history/figures/31-1.png"
    ],
    "path": "history/phase-31.md"
   },
   {
    "n": "32",
    "title": "Learning from successful and harmful actions",
    "intro": "E and F used a pretrained d1 decision head. We trained an otherwise matched randomly initialized head as the starting point for H. Each used the same three seeds, 12 epochs, randomly ordered minibatches, a preference loss, outcome prediction and imitation of successful controls. We oversampled repeated interventions. The inaction alternative was included during preference training. A decreasing training loss alone cannot establish generalization.",
    "pics": [
     "history/figures/32-1.png"
    ],
    "path": "history/phase-32.md"
   },
   {
    "n": "33",
    "title": "What changed after online feedback?",
    "intro": "G continued from F. H continued from its randomly initialized counterpart after identical supervised training. Each received 96 fresh feedback steps per seed on the same training subjects, for 576 online actions. Each step sampled an action, applied it to Qwen, measured the reward and restored Qwen. The gradient update used the reward relative to the predicted outcome plus supervised feedback on the five prediction targets.",
    "pics": [
     "history/figures/33-1.png"
    ],
    "path": "history/phase-33.md"
   },
   {
    "n": "34",
    "title": "Which controller edited most reliably?",
    "intro": "Every controller proposed an edit for the same 200 new CounterFact subjects.",
    "pics": [
     "history/figures/34-1.png"
    ],
    "path": "history/phase-34.md"
   },
   {
    "n": "35",
    "title": "Does the edit transfer beyond the scoring prompt?",
    "intro": "zsRE uses the same policy scores, with 50 selected from 100 new questions.",
    "pics": [
     "history/figures/35-1.png"
    ],
    "path": "history/phase-35.md"
   }
  ]
 },
 "4": {
  "name": "Reading internal traces",
  "summary": "We supplied measurements of Qwen’s intermediate computations. With traces, d1 achieved 13.0 strict successes per 100 selected edits and harmed 30.3. The matched random head achieved 9.7 successes.",
  "items": [
   {
    "n": "36",
    "title": "What Qwen does while answering",
    "intro": "For each prompt we recorded the subject end, prompt end and up to four generated tokens. A short completion repeats its last slot. Each layer has 32 values per position summarizing activations, attention or recurrent mixing, target logits and weighted channel groups. The lens applies Qwen’s final normalization and output weights at each layer. Intermediate readings are diagnostic. The pilot used 20 training cases.",
    "pics": [
     "history/figures/36-1.png"
    ],
    "path": "history/phase-36.md"
   },
   {
    "n": "37",
    "title": "Predicting the first token from a partial trace",
    "intro": "Given the subject and relation marker and the two prompt slots through the indicated depth, the controller predicts which of two first tokens Qwen favors at the final layer. We zero all 52 older features and generated positions. Traces come from a causal replay. The deepest partial trace ends one layer early.",
    "pics": [
     "history/figures/37-1.png"
    ],
    "path": "history/phase-37.md"
   },
   {
    "n": "38",
    "title": "Which parts of the computation matter?",
    "intro": "We intervened at one layer per quarter of the network.",
    "pics": [
     "history/figures/38-1.png"
    ],
    "path": "history/phase-38.md"
   },
   {
    "n": "39",
    "title": "Learning from real changes to the weights",
    "intro": "We paired edits with the same layer, matrix and controls except strength on 100 training subjects.",
    "pics": [
     "history/figures/39-1.png"
    ],
    "path": "history/phase-39.md"
   },
   {
    "n": "40",
    "title": "Do decisions depend on the right trace?",
    "intro": "Each intervention changes only the indicated inputs to I. A selection change counts both entries and exits in the top 100. The wrong-subject check rotates full traces by 51 positions while retaining the request and original features. We applied those additional proposals on 50 preselected subjects. Input sensitivity alone cannot show whether a trace improves the edits.",
    "pics": [
     "history/figures/40-1.png"
    ],
    "path": "history/phase-40.md"
   },
   {
    "n": "41",
    "title": "What did the controllers change?",
    "intro": "A decision ranks 24 layers and predicts the matrix, strength, channel gates, density and blending controls. Two revisions use the model’s own outcome estimates. The executor uses Qwen gradients and reference prompts to construct a low-rank update. Counts of changed entries and norms describe selected edits. The layer plot covers all proposals. Examples are the first selected success and first damage case available for I at seed 2101.",
    "pics": [
     "history/figures/41-1.png"
    ],
    "path": "history/phase-41.md"
   },
   {
    "n": "42",
    "title": "Can d1 anticipate success and harm?",
    "intro": "Forecasts were saved before testing. We scored every proposed edit to avoid measuring prediction quality only on selected cases. AUROC measures ranking, with chance at 0.5. The Brier score measures squared probability error, where smaller is better. C has no learned forecast. The harm AUROC for I is only 0.561. Ranking the size of a short activation intervention and predicting damage to related facts are different tasks.",
    "pics": [
     "history/figures/42-1.png"
    ],
    "path": "history/phase-42.md"
   },
   {
    "n": "43",
    "title": "Ten versions on fresh CounterFact requests",
    "intro": "Each controller selects 100 of the same 200 fresh CounterFact requests.",
    "pics": [
     "history/figures/43-1.png"
    ],
    "path": "history/phase-43.md"
   },
   {
    "n": "44",
    "title": "Which edits survive a change of wording?",
    "intro": "Each controller selected 50 of 100 fresh zsRE requests.",
    "pics": [
     "history/figures/44-1.png"
    ],
    "path": "history/phase-44.md"
   },
   {
    "n": "45",
    "title": "General ability, replay and the verdict",
    "intro": "We scored the same 70 MMLU-Pro questions across 14 subjects under three separate edits per controller, using seed 2101.",
    "pics": [
     "history/figures/45-1.png"
    ],
    "path": "history/phase-45.md"
   }
  ]
 },
 "5": {
  "name": "Mapping weight groups",
  "summary": "Six graphs represented relationships among groups of weights. The graph controller achieved 15.7 successes per 100 selected edits, compared with 16.3 for the random head. We could not attribute an advantage to the graph connections.",
  "items": [
   {
    "n": "46",
    "title": "How we represented Qwen’s weights",
    "intro": "Each of Qwen’s 24 MLP down projections contributes eight groups of 768 input channels. We use these 192 nodes to summarize relationships between weights. A group can connect to up to eight other groups per relation. Each row distributes one unit of weight unless it has no destination. The maps pool groups into layers. All inputs used to choose edges came from the original Qwen weights or 192 training prompts. The graph stays fixed on new subjects.",
    "pics": [
     "history/figures/46-1.png"
    ],
    "path": "history/phase-46.md"
   },
   {
    "n": "47",
    "title": "Which groups are close in each graph?",
    "intro": "Structure links all eight groups at the next layer. The weight graph uses absolute cosine similarity of mean down-projection columns. Activation and gradient edges use positive correlations of log activation norms and signed, compressed derivatives of the requested log probability with respect to group gates. The interference proxy correlates alignment with two reference prompts. It estimates shared usage and does not establish that a fact will be damaged.",
    "pics": [
     "history/figures/47-1.png"
    ],
    "path": "history/phase-47.md"
   },
   {
    "n": "48",
    "title": "What changed after a group was suppressed?",
    "intro": "We separately zeroed the eight groups at the last prompt token on eight training subjects per layer. Each batch had two unmodified rows for an equality check. The causal graph uses the mean relative change in downstream MLP inputs. It can include indirect effects through other layers. The last layer has no downstream MLP. Its groups can still change the answer.",
    "pics": [
     "history/figures/48-1.png"
    ],
    "path": "history/phase-48.md"
   },
   {
    "n": "49",
    "title": "How the twelve controllers learned",
    "intro": "A and B reuse Milestone 4 adapters. C ranks a fixed layer-zero edit by the starting margin. D uses a numerical network. E through J each get a single relation, while K and L get all six. The graph aggregates neighbors using fixed weights. A learned projection feeds these messages into d1’s decision transformer. L starts with a randomly initialized decision head and shares the pretrained request encoder.",
    "pics": [
     "history/figures/49-1.png"
    ],
    "path": "history/phase-49.md"
   },
   {
    "n": "50",
    "title": "Which weights did the policies edit?",
    "intro": "The controller ranks layers and sets matrix choice, channel gates, direction controls, strength and density.",
    "pics": [
     "history/figures/50-1.png"
    ],
    "path": "history/phase-50.md"
   },
   {
    "n": "51",
    "title": "Can the graph predict intervention effects?",
    "intro": "Before scoring, we locked forecasts on 40 unseen CounterFact subjects. At four layers per subject we measured the effect of suppressing the highest-energy MLP group, suppressing the mixer, or restoring a clean subject state after corrupting its embedding. Each subject contributes a rank correlation across 12 absolute effects. We average seeds and bootstrap the 40 subjects. A constant vector receives zero correlation.",
    "pics": [
     "history/figures/51-1.png"
    ],
    "path": "history/phase-51.md"
   },
   {
    "n": "52",
    "title": "Can it predict success and damage?",
    "intro": "Each policy forecast the outcomes of its own proposals before testing. We measured every proposal including skipped ones. An AUROC of 0.5 corresponds to chance ranking. Smaller Brier scores mean lower squared probability error. C has no learned forecast. An easy-to-predict action can still be ineffective.",
    "pics": [
     "history/figures/52-1.png"
    ],
    "path": "history/phase-52.md"
   },
   {
    "n": "53",
    "title": "Twelve versions on unseen CounterFact requests",
    "intro": "Each controller selects 100 of the same 200 fresh CounterFact requests.",
    "pics": [
     "history/figures/53-1.png"
    ],
    "path": "history/phase-53.md"
   },
   {
    "n": "54",
    "title": "Does the right wiring matter?",
    "intro": "Keeping K’s adapters and the original request fixed, we permuted destination identities with a common random permutation or replaced edges with self-links. We also removed messages or request context for sensitivity checks. Selection changes count both entries and exits in the top 100. Layer changes cover all 200 requests.",
    "pics": [
     "history/figures/54-1.png"
    ],
    "path": "history/phase-54.md"
   },
   {
    "n": "55",
    "title": "When should the controller abstain?",
    "intro": "The threshold maximizes validation reward on 80 edit requests and 20 already-correct reversals of validation facts.",
    "pics": [
     "history/figures/55-1.png"
    ],
    "path": "history/phase-55.md"
   },
   {
    "n": "56",
    "title": "Do the changes transfer to new questions?",
    "intro": "Each controller selected 50 of 100 fresh zsRE requests. Strict requires complete teacher-forced source and newly complete rephrase tokens without losing any previously correct locality token. All twelve versions achieved zero strict successes. The graph shows the smaller changes in token accuracy.",
    "pics": [
     "history/figures/56-1.png"
    ],
    "path": "history/phase-56.md"
   },
   {
    "n": "57",
    "title": "General ability, reproducibility and conclusion",
    "intro": "Each version received the same 70 fresh MMLU-Pro questions covering 14 subjects after each of three independent edits at seed 2101. The 210 responses reuse questions. BoolQ measures the decision heads on all 3,270 validation items. C and D bypass d1. The unmodified head scored 2409 and K scored 2406. The original BoolQ validation split is reused across milestones.",
    "pics": [
     "history/figures/57-1.png"
    ],
    "path": "history/phase-57.md"
   }
  ]
 },
 "6": {
  "name": "Combining signals",
  "summary": "With request-specific graphs and intervention feedback, both the pretrained head and its matched random control averaged 23.0 strict successes per 100 selected requests.",
  "items": [
   {
    "n": "58",
    "title": "How much of d1 learned?",
    "intro": "A, B and D reuse stored earlier controllers.",
    "pics": [
     "history/figures/58-1.png"
    ],
    "path": "history/phase-58.md"
   },
   {
    "n": "59",
    "title": "What changed with query-specific graphs?",
    "intro": "We recorded 650 fresh traces. First-token replay without a cache agreed with cached generation on 644 cases. We kept all discrepancies. Mean relative trace quantization error was 2.0%. This check is separate from the edit reload checks.",
    "pics": [
     "history/figures/59-1.png"
    ],
    "path": "history/phase-59.md"
   },
   {
    "n": "60",
    "title": "What happened in controlled training edits?",
    "intro": "On training subjects the low-dose sparse edit in early layers achieved 17 strict successes, with 18 harmful edits. A higher dose produced 22 successes and 41 harmful edits. Direct high-dose changes in later layers produced zero strict successes and harmed 118 of 128 requests.",
    "pics": [
     "history/figures/60-1.png"
    ],
    "path": "history/phase-60.md"
   },
   {
    "n": "61",
    "title": "Can d1 predict the outcome?",
    "intro": "On all proposals M estimated a 5.9% chance of damaging a neighboring fact on average. Actual damage occurred in 19.8%. The corresponding success predictions averaged 7.5% against 19.8% observed.",
    "pics": [
     "history/figures/61-1.png"
    ],
    "path": "history/phase-61.md"
   },
   {
    "n": "62",
    "title": "Which weights did each controller change?",
    "intro": "On these same subjects M changed 3.44 million entries per selected edit compared with 7.54 million for the previous graph model B. Sparsity did not ensure fewer neighbor losses. M and N each made 46 strict changes per 200 requests on average, with different rankings. Selecting requests with N and applying M’s changes gave 25.5 successes per 100 retrospectively. This exploratory combination requires a new test set before drawing conclusions.",
    "pics": [
     "history/figures/62-1.png"
    ],
    "path": "history/phase-62.md"
   },
   {
    "n": "63",
    "title": "Did feedback help on fresh requests?",
    "intro": "On the matched 50-subject panel, d1 went from 10.3 to 12.0 strict successes and from 14.3 to 9.0 harmful edits after feedback. The paired success interval still includes zero. Free selection was sensitive to the training seed, ranging from 29 to 118 accepted edits for M and 0 to 374 for N out of 400.",
    "pics": [
     "history/figures/63-1.png"
    ],
    "path": "history/phase-63.md"
   },
   {
    "n": "64",
    "title": "Fourteen versions at equal coverage",
    "intro": "Per 100 selected CounterFact edits, the combined d1 system averaged 23.0 strict successes and 24.2 harmful edits. The matched random head averaged 23.0 and 24.5. The paired success difference was 0.0 [-4.8, +4.8] with a 95% interval. On these subjects the paired success difference for M compared with the older graph system B was +3.8 [-0.5, +8.2] per 100. The interval includes zero. Fixed layer zero lost fewer neighboring answers than M.",
    "pics": [
     "history/figures/64-1.png"
    ],
    "path": "history/phase-64.md"
   },
   {
    "n": "65",
    "title": "Do edits transfer and preserve other skills?",
    "intro": "M achieved 0.0 strict zsRE successes per 100 selected edits. On the 50 generated CounterFact paraphrases it had 2 answer hits. On MQuAKE it had 0 hits across 150 follow-up questions. These tests use first-seed generations on shared subjects. They measure something different from ranking the requested answer over one alternative.",
    "pics": [
     "history/figures/65-1.png"
    ],
    "path": "history/phase-65.md"
   }
  ]
 },
 "7": {
  "name": "Choosing versus changing",
  "summary": "Swapping which controller selected a request and which edited it separated two skills. Selection alone could move the measured success rate.",
  "items": [
   {
    "n": "66",
    "title": "Which matters more, selection or editing?",
    "intro": "Each row pairs one controller’s top 200 requests with another controller’s recorded edits on those same requests. The comparison uses all 400 available outcomes for each editor, so there is no guesswork about a skipped edit. Switching from G’s selection to H’s raised G’s success count from 23.3 to 25.7 per 100. With H selecting, the two editors tied on strict success to one decimal. These swaps are descriptive.",
    "pics": [
     "history/figures/66-1.png"
    ],
    "path": "history/phase-66.md"
   },
   {
    "n": "67",
    "title": "Which Qwen weights actually changed?",
    "intro": "G used 22 of 24 layers. The learned controllers supplied the layer, channel scores and continuous parameters. The executor chose the highest-scoring groups of 192 input channels and constructed a rank-one change from Qwen3.5-2B-Base activations and gradients. The sparse path was restricted to down projections. The experiment did not give d1 unconstrained control of individual weights.",
    "pics": [
     "history/figures/67-1.png"
    ],
    "path": "history/phase-67.md"
   },
   {
    "n": "68",
    "title": "Can d1 anticipate success and harm?",
    "intro": "G predicted 56.0% strict success and 6.3% harm. The measured rates were 20.3% and 23.2%. These rates include all proposals, even the ones the model ranked below the cutoff. An AUROC of 0.5 means chance ranking. Smaller Brier scores indicate smaller probability errors.",
    "pics": [
     "history/figures/68-1.png"
    ],
    "path": "history/phase-68.md"
   },
   {
    "n": "69",
    "title": "What did the controllers learn during training?",
    "intro": "The frozen request encoder supplied context. We adapted each base head for eight supervised epochs and collected paired feedback from real Qwen edits on the same 256 training requests per seed. M starts from d1’s pretrained head, N from random initialization. Drift is the L2 change in the tracked head parameters. The counts below describe training feedback, which was separate from the test subjects.",
    "pics": [
     "history/figures/69-1.png"
    ],
    "path": "history/phase-69.md"
   },
   {
    "n": "70",
    "title": "Do revisions help when the requests stay fixed?",
    "intro": "G raised its own score on 374.7 of 400 proposals per seed. The net change was +2.3 strict successes and -11.7 harmful edits. Most increases in the score therefore did not produce a new strict success.",
    "pics": [
     "history/figures/70-1.png"
    ],
    "path": "history/phase-70.md"
   },
   {
    "n": "71",
    "title": "When would the controllers abstain?",
    "intro": "With a freely chosen number of edits, G acted on 110.0 of 400 requests and caused harm on 31.3. These totals depend on coverage. Phase 72 fixes the number of edits for a fair comparison.",
    "pics": [
     "history/figures/71-1.png"
    ],
    "path": "history/phase-71.md"
   },
   {
    "n": "72",
    "title": "Eight versions at equal coverage",
    "intro": "We selected the highest-ranked 200 of 400 CounterFact requests and 100 of 200 zsRE requests per run. Both panels screened for initial source failures. Each version used seeds 2101, 2107 and 2111 except deterministic C. These are study-specific benchmark subsets. The first table reports outcomes per 100 selected. Subsequent tables include skips at their original scores.",
    "pics": [
     "history/figures/72-1.png"
    ],
    "path": "history/phase-72.md"
   },
   {
    "n": "73",
    "title": "Do the changes carry over to generated answers?",
    "intro": "The first seed was tested with forced edits on 50 CounterFact and 50 MQuAKE requests. We checked whether the first 12 generated tokens began with an accepted answer, ignoring case. MQuAKE uses only the first rewrite. First measures that rewrite. Any counts subjects with at least one multi-hop hit, and total counts hits across 150 questions. Prefix matches can include degenerate text.",
    "pics": [
     "history/figures/73-1.png"
    ],
    "path": "history/phase-73.md"
   }
  ]
 },
 "8": {
  "name": "Calibrating forecasts",
  "summary": "Better probability estimates did not always change which edits the policy made. We checked free answers separately from preference scores.",
  "items": [
   {
    "n": "74",
    "title": "What changed when only edit strength varied?",
    "intro": "We selected 160 training subjects from the earlier feedback panel without using test performance. For each subject we replayed a single sparse proposal from the first Milestone 7 seed, alternating between the two parent heads. Only its strength control changed, from −1.1 through 0 to +1.1. The actual update scale depends on the layer norm. Qwen’s original weights were restored after each trial.",
    "pics": [
     "history/figures/74-1.png"
    ],
    "path": "history/phase-74.md"
   },
   {
    "n": "75",
    "title": "Can d1 learn from generated answers?",
    "intro": "We froze the d1-Omni-600M request encoder. For each seed we adapted a pretrained head M and a matched head N that started with random weights. Both used the same Qwen traces, graph inputs, eight supervised epochs and feedback from 256 training requests each. The original training pool contained 400 requests and 20 clean reversals. Head drift is the L2 change of the tracked head parameters.",
    "pics": [
     "history/figures/75-1.png"
    ],
    "path": "history/phase-75.md"
   },
   {
    "n": "76",
    "title": "Did recalibration fix overconfidence?",
    "intro": "The first 40 validation subjects fitted a separate regularized logistic correction for each applicable policy and seed. C recalibrates strict success. D recalibrates harm and the expected fraction of neighbors lost. E, F and G recalibrate all three. Corrections adjust rankings after proposal generation. They cannot repair an individual weight change. A, C and D therefore have identical outcomes when every edit is forced.",
    "pics": [
     "history/figures/76-1.png"
    ],
    "path": "history/phase-76.md"
   },
   {
    "n": "77",
    "title": "What changed inside Qwen?",
    "intro": "The 24 Qwen layers each have 32 channel groups. The learned controls determine the layer, select 4–16 groups of 192 inputs each and set the magnitude and mixing coefficients. A fixed executor constructs the rank-one update from activations and gradients and writes it to a down projection. Every edit was reversed. This design still constrains the matrices and update family available to d1.",
    "pics": [
     "history/figures/77-1.png"
    ],
    "path": "history/phase-77.md"
   },
   {
    "n": "78",
    "title": "When did the controllers choose to skip?",
    "intro": "For each run we chose the score cutoff using the remaining 40 validation requests and 20 clean reversals. Each strict success earned 2 points. A harmful edit cost 1.35 points, a lost neighbor cost 0.255 and any edit cost 0.06. Ties favored fewer edits. The same cutoff was then applied to CounterFact and zsRE without test tuning.",
    "pics": [
     "history/figures/78-1.png"
    ],
    "path": "history/phase-78.md"
   },
   {
    "n": "79",
    "title": "Seven controllers at equal coverage",
    "intro": "For each run we selected the highest-ranked 200 of 400 CounterFact and 100 of 200 zsRE requests. Subjects were screened for source failure. Three training seeds were paired across controllers. A, C and D differ only in request ranking. Their identical edits were measured once per seed and checked again in the independent replay. The evaluation therefore covers 12,600 policy outcomes from 9,000 distinct policy-by-case executions, before any replay.",
    "pics": [
     "history/figures/79-1.png"
    ],
    "path": "history/phase-79.md"
   },
   {
    "n": "80",
    "title": "Did Qwen actually give the requested answer?",
    "intro": "We forced each policy’s proposal on the same 100 randomly selected CounterFact cases from seed 2101 and generated 12 tokens per prompt. Source and rephrase measure case-insensitive target prefixes with a word boundary. Both counts matches on both prompts. New joint success requires strict preference success and both prefixes after editing when they were not both present before. The registered goal for F was 10 of 100.",
    "pics": [
     "history/figures/80-1.png"
    ],
    "path": "history/phase-80.md"
   },
   {
    "n": "81",
    "title": "Did other abilities survive the edit?",
    "intro": "The MQuAKE sample contains 50 single-rewrite cases. First measures direct rewrite prefix matches. Any counts subjects with at least one accepted multi-hop prefix. Total counts correct multi-hop prefixes among 150 questions. Every selected strict zsRE success was independently replayed and tested with free generation on the source, rephrase and locality prompt.",
    "pics": [
     "history/figures/81-1.png"
    ],
    "path": "history/phase-81.md"
   }
  ]
 },
 "9": {
  "name": "The original comparison",
  "summary": "At 50% coverage on 800 subjects, three training pairs gave F 16.75 and G 14.25 successes per 100 selected requests. The interval for the gap included zero. The revision below evaluates all requests.",
  "items": [
   {
    "n": "82",
    "title": "Locked design and power",
    "intro": "One confirmatory question. Does initializing the decision head from d1-Omni improve the number of strict successes per 100 selected CounterFact edits? The 600M request encoder is pretrained in both arms. A reconstructs the earlier policy, E adds strength training and calibration, F adds answer supervision, and G repeats F with a trained random-initialized head.",
    "pics": [
     "history/figures/82-1.png"
    ],
    "path": "history/phase-82.md"
   },
   {
    "n": "83",
    "title": "Independent evaluation",
    "intro": "With 400 edits allowed per 800 requests, the pretrained-head policy F achieved 16.75 strict successes per 100 edits.",
    "pics": [
     "history/figures/83-1.png"
    ],
    "path": "history/phase-83.md"
   },
   {
    "n": "84",
    "title": "Matched editing methods",
    "intro": "All eight methods were forced to edit the same 200 presampled requests.",
    "pics": [
     "history/figures/84-1.png"
    ],
    "path": "history/phase-84.md"
   },
   {
    "n": "85",
    "title": "Reproducibility and transfer",
    "intro": "The standard scorer reran 16 CounterFact and four zsRE subjects after a fresh load, across all 12 controller and seed combinations.",
    "pics": [
     "history/figures/85-1.png"
    ],
    "path": "history/phase-85.md"
   },
   {
    "n": "86",
    "title": "Evidence and limits",
    "intro": "With 400 edits allowed per 800 requests, the pretrained-head policy F achieved 16.75 strict successes per 100 edits.",
    "pics": [
     "history/figures/86-1.png"
    ],
    "path": "history/phase-86.md"
   }
  ]
 }
}, cases={"F": "<dl><div><dt>Layer</dt><dd>3</dd></div><div><dt>Input channels</dt><dd>2,112</dd></div><div><dt>Entries changed</dt><dd>4,095,523</dd></div><div><dt>Source margin</dt><dd>+2.125</dd></div><div><dt>Hidden margin</dt><dd>+1.312</dd></div><div><dt>Neighbors lost</dt><dd>0</dd></div></dl><p><strong>Policy F · Strict success</strong><br>Before the edit, the source margin was -2.438 and the hidden margin was -5.937.</p>", "G": "<dl><div><dt>Layer</dt><dd>4</dd></div><div><dt>Input channels</dt><dd>1,920</dd></div><div><dt>Entries changed</dt><dd>3,644,204</dd></div><div><dt>Source margin</dt><dd>+0.188</dd></div><div><dt>Hidden margin</dt><dd>-1.438</dd></div><div><dt>Neighbors lost</dt><dd>0</dd></div></dl><p><strong>Policy G · Paraphrase failed</strong><br>Before the edit, the source margin was -2.438 and the hidden margin was -5.937.</p>"};
const $=id=>document.getElementById(id);
const el=(name,text)=>{const n=document.createElement(name); if(text!=null)n.textContent=text; return n};
function activate(key,value){document.querySelectorAll('['+key+']').forEach(b=>b.setAttribute('aria-pressed',String(b.getAttribute(key)===value)))}
document.querySelectorAll('[data-arm]').forEach(b=>b.onclick=()=>{activate('data-arm',b.dataset.arm);$('changes').innerHTML=cases[b.dataset.arm]});
let milestone;
function drawPhase(){
 const p=milestone.items[$('phase').selectedIndex],body=$('phasebody');
 body.replaceChildren();
 const t=el('p',p.intro);t.style.marginTop='15px';body.append(t);
 p.pics.forEach((f,i)=>{
  const fig=el('figure'),a=el('a'),img=el('img');
  a.href=f;a.className='plot';img.src=f;img.alt=p.title+' · chart '+(i+1);img.loading='lazy';
  a.append(img);fig.append(a,el('figcaption','Phase '+p.n+' · '+p.title));body.append(fig)
 });
 const link=el('a','Open the archived phase notes ↗');link.href=p.path;body.append(link)
}
function selectMilestone(n){
 activate('data-m',n);milestone=historyData[n];const p=el('p',milestone.summary);
 $('miletext').replaceChildren(el('h3',n+' · '+milestone.name),p);
 $('phase').replaceChildren(...milestone.items.map((p,i)=>new Option(p.n+' · '+p.title,i)));
 drawPhase()
}
$('phase').onchange=drawPhase;
document.querySelectorAll('[data-m]').forEach(b=>b.onclick=()=>selectMilestone(b.dataset.m));
selectMilestone('1');
const viewer=$('viewer'),large=$('expanded');
document.addEventListener('click',e=>{
 const a=e.target.closest('a.plot');
 if(!a||e.ctrlKey||e.metaKey||e.shiftKey||!viewer.showModal)return;
 e.preventDefault();large.src=a.href;large.alt=a.querySelector('img').alt;large.className='';
 $('raw').href=a.href;$('zoom').textContent='Actual size';viewer.showModal();viewer.querySelector('.scroll').scrollTo(0,0)
});
viewer.onclick=e=>{if(e.target===viewer)viewer.close()};
$('close').onclick=()=>viewer.close();
$('zoom').onclick=()=>{$('zoom').textContent=large.classList.toggle('zoom')?'Fit chart':'Actual size'};
const menu=Array.from(document.querySelectorAll('.rail a'));
function active(){
 let current=menu[0];
 menu.forEach(a=>{if($(a.hash.slice(1)).getBoundingClientRect().top<innerHeight*.3)current=a});
 if(scrollY+innerHeight>=document.documentElement.scrollHeight-5)current=menu.at(-1);
 menu.forEach(a=>a.classList.toggle('current',a===current))
}
window.addEventListener('scroll',active,{passive:true});active();
let openDetails;
window.addEventListener('beforeprint',()=>{openDetails=document.querySelectorAll('details:not([open])');openDetails.forEach(d=>d.open=true);document.querySelectorAll('img').forEach(im=>im.loading='eager')});
window.addEventListener('afterprint',()=>openDetails?.forEach(d=>d.open=false));
