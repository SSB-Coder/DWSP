[All phases](README.md) · Milestone 3 · Phase 35

# Does the edit transfer beyond the scoring prompt?

zsRE uses the same policy scores, with 50 selected from 100 new questions. Strict requires all requested tokens correct on both wordings, newly correct on the hidden wording and preservation of previously correct locality tokens. Source, rephrase and locality are mean per-case token accuracies with the reference prefix supplied. Hidden first token is the accuracy before seeing any of the answer. B was the only version with a strict success at the matched budget. Its seed counts were 0, 2 and 1, covering two distinct subjects. G failed to make the first token correct on the selected hidden prompts. Even across all 100 forced proposals, G had zero strict successes.

For generation, seed 2101 was forced to edit 24 common CounterFact subjects and 20 single-edit MQuAKE-CF-3k-v2 cases. We greedily decoded up to 12 tokens. Answers must begin with the target at a word boundary, ignoring case and leading space. Multi-hop matches accept published aliases. Any of the three multi-hop prompts can qualify a case. G generated a matching answer on one hidden CounterFact rephrasing and no source prompt. On MQuAKE it matched two direct targets. No policy generated an accepted multi-hop answer on any of the 60 prompts.

We scored the d1 head on 3,270 BoolQ development examples using the shared frozen encoder. G answered 2,420 correctly, compared with 2,409 for the original head and 2,023 for H. H uses a randomized decision head and was never trained on BoolQ in this study. Its editing results and its ability to answer text questions are separate measurements. C and D bypass d1 and have no separate BoolQ score. MMLU-Pro used zero-shot answer-letter scoring on 70 fresh questions, five per category, repeated after each of three common isolated edits. We report distinct questions lost separately. These checks use the first seed. G scored 91 of 210 MMLU-Pro responses after editing, compared with 90 before. All three lost responses involved the same question. The net gain of one is too small to support a claim of improved general knowledge. The results are local evaluations on published datasets with custom splits and scoring rules. They cannot be read as official leaderboard scores.

A fresh Qwen load reproduced 48/48 exact checks of both scores and weight-change statistics. Replays assess repeatability on the same cases.

*Historical record. Labels and evaluation panels can change between milestones.*

### zsRE · 50 selected edits

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Locality | Hidden first token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Original d1 | 50.0 | 0.0 | 0.0 | 0.0 | 33.6% | 29.9% | 34.2% | 1.7% |
| B · Old random head | 50.0 | 1.0 | 0.0 | 0.0 | 35.3% | 31.1% | 34.1% | 4.3% |
| C · Fixed layer 0 | 50.0 | 0.0 | 4.0 | 5.0 | 30.4% | 28.4% | 33.2% | 0.0% |
| D · Numerical | 50.0 | 0.0 | 1.3 | 1.3 | 33.8% | 30.0% | 33.8% | 0.0% |
| E · Richer request | 50.0 | 0.0 | 0.0 | 0.0 | 34.3% | 30.6% | 34.1% | 0.0% |
| F · Action forecast | 50.0 | 0.0 | 0.3 | 0.3 | 34.4% | 30.6% | 34.2% | 0.0% |
| G · d1 + feedback | 50.0 | 0.0 | 1.0 | 1.0 | 33.8% | 30.4% | 34.0% | 0.0% |
| H · Random + feedback | 50.0 | 0.0 | 0.3 | 0.3 | 33.2% | 28.5% | 33.9% | 0.0% |

### zsRE · abstention allowed

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Locality | Hidden first token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Original d1 | 0.0 | 0.0 | 0.0 | 0.0 | 28.8% | 26.9% | 33.8% | 0.0% |
| B · Old random head | 1.7 | 0.0 | 0.0 | 0.0 | 29.0% | 27.1% | 33.8% | 0.3% |
| C · Fixed layer 0 | 3.0 | 0.0 | 0.0 | 0.0 | 28.8% | 26.9% | 33.8% | 0.0% |
| D · Numerical | 0.0 | 0.0 | 0.0 | 0.0 | 28.8% | 26.9% | 33.8% | 0.0% |
| E · Richer request | 3.7 | 0.0 | 0.0 | 0.0 | 29.2% | 27.3% | 33.8% | 0.0% |
| F · Action forecast | 11.3 | 0.0 | 0.0 | 0.0 | 30.5% | 28.1% | 33.8% | 0.0% |
| G · d1 + feedback | 8.0 | 0.0 | 0.0 | 0.0 | 30.0% | 27.6% | 33.8% | 0.0% |
| H · Random + feedback | 0.0 | 0.0 | 0.0 | 0.0 | 28.8% | 26.9% | 33.8% | 0.0% |

### Greedy generation

| Model | CF original / 24 | CF hidden / 24 | MQuAKE direct / 20 | Multi-hop cases / 20 | Multi-hop prompts / 60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 0 | 0 | 0 | 0 |
| A · Original d1 | 0 | 0 | 3 | 0 | 0 |
| B · Old random head | 2 | 0 | 7 | 0 | 0 |
| C · Fixed layer 0 | 0 | 0 | 2 | 0 | 0 |
| D · Numerical | 0 | 0 | 4 | 0 | 0 |
| E · Richer request | 0 | 0 | 4 | 0 | 0 |
| F · Action forecast | 0 | 1 | 2 | 0 | 0 |
| G · d1 + feedback | 0 | 1 | 2 | 0 | 0 |
| H · Random + feedback | 0 | 0 | 4 | 0 | 0 |

### Capability checks

| Model | BoolQ / 3270 | MMLU-Pro / 210 | Δ pp | Lost | Gained | Unique Qs lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 2409 | 90 | +0.00 | 0 | 0 | 0 |
| A · Original d1 | 2408 | 89 | -0.48 | 3 | 2 | 1 |
| B · Old random head | 1995 | 90 | +0.00 | 1 | 1 | 1 |
| C · Fixed layer 0 | N/A | 91 | +0.48 | 2 | 3 | 1 |
| D · Numerical | N/A | 89 | -0.48 | 3 | 2 | 1 |
| E · Richer request | 2428 | 89 | -0.48 | 2 | 1 | 1 |
| F · Action forecast | 2419 | 91 | +0.48 | 2 | 3 | 1 |
| G · d1 + feedback | 2420 | 91 | +0.48 | 3 | 4 | 1 |
| H · Random + feedback | 2023 | 89 | -0.48 | 2 | 1 | 1 |

| G · primary version | Target | Measured | Result |
| --- | ---: | ---: | ---: |
| Strict / 100 | ≥ 40 | 7.7 | Missed |
| Harmful / 100 | ≤ 10 | 15.3 | Missed |
| Strict AUROC | ≥ 0.75 | 0.612 | Missed |
| Harm AUROC | ≥ 0.80 | 0.548 | Missed |
| zsRE strict / 50 | ≥ 15 | 0.0 | Missed |
| MMLU-Pro change | ≥ −1 pp | +0.48 pp | Met |
| G minus H strict | 95% lower bound > 0 | -9.0 [-14.0, -4.7] | Missed |

![Phase 35 · Does the edit transfer beyond the scoring prompt? · 1](figures/35-1.png)

Source: master notebook, cells 182–183 (one-based). [Date provenance](README.md#dates).
