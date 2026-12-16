[All phases](README.md) · Milestone 2 · Phase 25

# Does the change transfer?

zsRE reserves a hidden rephrase and a locality question. A strict success requires exact teacher-forced target tokens on both wordings, a newly correct rephrasing and preservation of all previously correct locality tokens. The last three percentages include skips. We reused the source question when there was no practice paraphrase.

Every policy skipped all 100 zsRE questions under its validation cutoff. At 50 forced edits per policy, **no target’s first token became the top prediction on either wording**. Later tokens sometimes improved when the correct preceding tokens were supplied. This explains the positive token averages alongside zero strict successes. In the separate 24-case CounterFact generation sample, the requested answer never appeared as the first words on either wording, before or after editing.

We tested the first 24 selected CounterFact subjects in test order. We also ran **native2101** on 20 single-edit MQuAKE-CF-3k-v2 cases. Direct target matches rose from 0 to 4 of 20, with zero accepted multi-hop completions across 60 prompts. For MQuAKE we tested the direct target and three published multi-hop questions per case. A match requires the generated text to begin with a target or accepted alias, ignoring case and leading whitespace, at a word boundary. Generation used up to eight direct tokens and ten multi-hop tokens.

On the 3,270 labeled BoolQ development items, adapting d1’s text head changed 11 answers. Five became correct and six became wrong, for a net loss of one. The Qwen capability check uses zero-shot answer-letter scoring on 70 previously unused MMLU-Pro questions, five per category, repeated after three isolated edits. These are local evaluations on published datasets. The small transfer panels cannot establish broad competence.

*Historical record. Labels and evaluation panels can change between milestones.*

### zsRE · 50 edits per policy

| Policy | Edits | Strict | Harmful | Lost | Source | Rephrase | Locality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous F | 50.0 | 0.0 | 0.0 | 0.0 | 27.7% | 27.2% | 30.3% |
| Supervised d1 | 50.0 | 0.0 | 0.0 | 0.0 | 27.4% | 27.7% | 30.4% |
| Offline bandit | 50.0 | 0.0 | 0.0 | 0.0 | 26.4% | 26.8% | 30.3% |
| Preservation | 50.0 | 0.0 | 0.0 | 0.0 | 26.0% | 26.5% | 30.4% |
| Online bandit | 50.0 | 0.0 | 0.0 | 0.0 | 26.8% | 26.8% | 30.3% |

### zsRE · validation cutoffs

| Policy | Edits | Strict | Harmful | Lost | Source | Rephrase | Locality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous F | 0.0 | 0.0 | 0.0 | 0.0 | 24.0% | 24.3% | 30.3% |
| Supervised d1 | 0.0 | 0.0 | 0.0 | 0.0 | 24.0% | 24.3% | 30.3% |
| Offline bandit | 0.0 | 0.0 | 0.0 | 0.0 | 24.0% | 24.3% | 30.3% |
| Preservation | 0.0 | 0.0 | 0.0 | 0.0 | 24.0% | 24.3% | 30.3% |
| Online bandit | 0.0 | 0.0 | 0.0 | 0.0 | 24.0% | 24.3% | 30.3% |

### Direct counts for the validation-selected checkpoint

| Test | Denominator | Before | After |
| --- | ---: | ---: | ---: |
| CounterFact generated · original | 24 | 0 | 0 |
| CounterFact generated · hidden | 24 | 0 | 0 |
| MQuAKE · direct target | 20 | 0 | 4 |
| MQuAKE · any wording | 20 | 0 | 0 |
| MQuAKE · individual prompts | 60 | 0 | 0 |
| BoolQ · d1 head | 3270 | 2409 | 2408 |
| MMLU-Pro · repeated responses | 210 | 66 | 63 |

MMLU-Pro changed by **-1.43 percentage points** across the three isolated edits. Qwen lost 3 previously correct responses and gained 0. All three losses came from one question, ID 4882, repeated across edits.

| Edited subject | ID | Before / 70 | After / 70 | Lost | Gained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mark Walters | 15018 | 22 | 21 | 1 | 0 |
| Dargaud | 19139 | 22 | 21 | 1 | 0 |
| Eva Ionesco | 13956 | 22 | 21 | 1 | 0 |

| CounterFact+ · 1,600 prefixed prompts | Original | After matched selection |
| --- | ---: | ---: |
| native2101 | 63.8% | 60.9% |
| oldF | 63.8% | 60.9% |

![Phase 25 · Does the change transfer? · 1](figures/25-1.png)

Source: master notebook, cells 154–155 (one-based). [Date provenance](README.md#dates).
