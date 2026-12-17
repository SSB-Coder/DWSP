[All phases](README.md) · Milestone 4 · Phase 44

# Which edits survive a change of wording?

Each controller selected 50 of 100 fresh zsRE requests. Strict requires complete teacher-forced source and newly complete rephrase tokens without losing a previously correct locality token. I had zero strict zsRE successes in each seed. The lower table measures greedy output on 50 fixed CounterFact subjects and 20 MQuAKE single-edit cases at seed 2101. A hit starts with the answer or an accepted alias in up to 12 generated tokens. On this panel I generated the requested answer on 7 of 50 source prompts and 2 of 50 rephrases. All ten versions missed all 60 MQuAKE follow-up questions. These are study-specific tests on real benchmark subsets, separate from official leaderboard scores.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Locality | Hidden first token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Previous d1 | 50.0 | 0.0 | 1.3 | 1.3 | 30.8% | 30.4% | 33.1% | 0.0% |
| B · Previous random | 50.0 | 0.3 | 1.0 | 1.0 | 32.4% | 32.0% | 32.9% | 0.3% |
| C · Fixed layer 0 | 50.0 | 0.0 | 1.0 | 1.0 | 30.6% | 29.6% | 33.4% | 0.0% |
| D · Numerical + trace | 50.0 | 0.0 | 2.3 | 2.3 | 31.6% | 31.2% | 32.6% | 1.0% |
| E · Activations | 50.0 | 0.0 | 1.7 | 1.7 | 30.5% | 30.5% | 33.0% | 0.0% |
| F · Add logits | 50.0 | 0.0 | 1.7 | 1.7 | 30.3% | 30.4% | 33.0% | 0.0% |
| G · Full trace | 50.0 | 0.0 | 1.3 | 1.3 | 30.7% | 31.0% | 32.9% | 0.0% |
| H · Interventions | 50.0 | 0.0 | 1.0 | 1.0 | 30.4% | 31.2% | 32.9% | 0.0% |
| I · d1 + feedback | 50.0 | 0.0 | 1.7 | 1.7 | 30.4% | 30.5% | 33.0% | 0.0% |
| J · Random + feedback | 50.0 | 0.0 | 1.7 | 1.7 | 30.6% | 30.6% | 33.0% | 0.0% |

| Unedited | Edits | Strict | Harmful | Lost | Source | Rephrase | Locality | Hidden first token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | 0.0 | 0.0 | 0.0 | 0.0 | 29.3% | 29.7% | 32.9% | 0.0% |

| Greedy | CF source /50 | CF rephrase /50 | MQuAKE source /20 | Any chain /20 | Questions /60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 0 | 0 | 0 | 0 |
| A · Previous d1 | 1 | 2 | 3 | 0 | 0 |
| B · Previous random | 4 | 2 | 1 | 0 | 0 |
| C · Fixed layer 0 | 4 | 2 | 1 | 0 | 0 |
| D · Numerical + trace | 3 | 4 | 2 | 0 | 0 |
| E · Activations | 4 | 2 | 1 | 0 | 0 |
| F · Add logits | 4 | 2 | 2 | 0 | 0 |
| G · Full trace | 8 | 2 | 1 | 0 | 0 |
| H · Interventions | 7 | 2 | 2 | 0 | 0 |
| I · d1 + feedback | 7 | 2 | 2 | 0 | 0 |
| J · Random + feedback | 4 | 2 | 3 | 0 | 0 |

![Phase 44 · Which edits survive a change of wording? · 1](figures/44-1.png)

Source: master notebook, cells 208–209 (one-based). [Date provenance](README.md#dates).
