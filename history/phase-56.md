[All phases](README.md) · Milestone 5 · Phase 56

# Do the changes transfer to new questions?

Each controller selected 50 of 100 fresh zsRE requests. Strict requires complete teacher-forced source and newly complete rephrase tokens without losing any previously correct locality token. All twelve versions achieved zero strict successes. The graph shows the smaller changes in token accuracy.

The lower table uses up to 12 generated tokens on 50 fixed CounterFact subjects and 20 single-edit MQuAKE cases at seed 2101. A hit starts with the requested answer or an accepted alias. K got 2 of 50 hidden CounterFact wordings and 0 of 60 follow-up questions. We used real benchmark data with filtered subsets and study-specific scoring. These are separate from leaderboard scores.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Locality | Hidden first token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M4 full trace | 50.0 | 0.0 | 2.7 | 3.0 | 33.0% | 33.6% | 36.6% | 0.0% |
| B · M4 activations | 50.0 | 0.0 | 2.3 | 3.0 | 32.5% | 33.0% | 36.8% | 0.0% |
| C · Fixed layer 0 | 50.0 | 0.0 | 3.0 | 3.0 | 32.2% | 32.2% | 36.6% | 0.0% |
| D · Numeric graph | 50.0 | 0.0 | 2.0 | 2.7 | 32.7% | 33.4% | 36.7% | 0.0% |
| E · Structure | 50.0 | 0.0 | 2.0 | 2.7 | 33.1% | 33.0% | 36.8% | 0.0% |
| F · Weights | 50.0 | 0.0 | 2.0 | 3.3 | 33.1% | 33.7% | 36.7% | 0.0% |
| G · Activations | 50.0 | 0.0 | 2.0 | 3.3 | 32.8% | 32.9% | 36.9% | 0.0% |
| H · Gradients | 50.0 | 0.0 | 1.7 | 2.7 | 33.0% | 33.6% | 36.8% | 0.0% |
| I · Interventions | 50.0 | 0.0 | 2.0 | 2.3 | 33.9% | 33.6% | 36.8% | 0.0% |
| J · Interference | 50.0 | 0.0 | 2.3 | 3.0 | 33.1% | 33.5% | 36.7% | 0.0% |
| K · Graph + feedback | 50.0 | 0.0 | 2.0 | 2.7 | 33.3% | 34.0% | 36.7% | 0.0% |
| L · Random + feedback | 50.0 | 0.0 | 2.0 | 2.3 | 31.9% | 32.6% | 36.8% | 0.0% |

| Unedited | Edits | Strict | Harmful | Lost | Source | Rephrase | Locality | Hidden first token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | 0.0 | 0.0 | 0.0 | 0.0 | 27.9% | 29.6% | 36.9% | 0.0% |

| Greedy | CF source /50 | CF rephrase /50 | MQuAKE source /20 | Any chain /20 | Questions /60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 0 | 0 | 0 | 0 |
| A · M4 full trace | 5 | 3 | 1 | 0 | 0 |
| B · M4 activations | 6 | 3 | 0 | 0 | 0 |
| C · Fixed layer 0 | 4 | 3 | 0 | 0 | 0 |
| D · Numeric graph | 8 | 5 | 2 | 0 | 0 |
| E · Structure | 7 | 3 | 2 | 0 | 0 |
| F · Weights | 5 | 3 | 2 | 0 | 0 |
| G · Activations | 7 | 3 | 1 | 0 | 0 |
| H · Gradients | 6 | 3 | 2 | 0 | 0 |
| I · Interventions | 6 | 3 | 0 | 0 | 0 |
| J · Interference | 9 | 3 | 2 | 0 | 0 |
| K · Graph + feedback | 6 | 2 | 1 | 0 | 0 |
| L · Random + feedback | 4 | 1 | 0 | 0 | 0 |

![Phase 56 · Do the changes transfer to new questions? · 1](figures/56-1.png)

Source: master notebook, cells 240–241 (one-based). [Date provenance](README.md#dates).
