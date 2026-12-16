[All phases](README.md) · Milestone 2 · Phase 20

# Does pretrained d1 contribute?

**Question.** Does the pretrained decision head help when request information and numerical evidence are held fixed?

Qwen3.5-2B-Base supplied unmodified activations and full-answer gradients. The d1-Omni-600M encoder produced a request vector in a separate pass. We adapted the two-block d1 decision head, including a rank-eight residual inside the last feed-forward layer. The native and randomly initialized heads used the same d1 request vectors, inputs, edit executor, training cases and seeds. The numerical control uses a smaller network without the text representation.

We trained on four randomized trials per subject from 400 earlier training subjects and selected checkpoints on 80 validation subjects. We screened out cases where the base checkpoint already passed the source test. We required compatible answer tokenization and distinct first tokens for the new and old targets. The new tests contain 200 CounterFact and 100 zsRE subjects plus 20 separate multi-hop cases. After case and whitespace normalization the 320 names were disjoint from 1,320 historical subjects. Aliases may escape this test. Each controller selected 100 of the 200 CounterFact subjects before measuring any changes. A strict edit must win on the original wording, newly win on a hidden rephrasing and keep all previously correct answers to eight hidden neighbors. A harmful edit loses at least one such answer. Lost counts individual answers.

The randomly initialized head averaged **21 strict successes**, compared with **14** for the pretrained head. The paired difference for pretrained minus random was **-7.0 [-12.7, -1.3]**. Both averaged 10.3 harmful edits. The random head was trained on the same labels and made deterministic choices at test time. The interval describes uncertainty across subjects for these trained models. Both models retain the pretrained request encoder. The comparison isolates the starting decision head within this design.

Counts are means across the same three seeds. Source, rephrase and neighboring accuracies include skipped cases. Request removal, within-split shuffling and rotation by 11 layer slots are inference interventions on the same supervised checkpoints.

*Historical record. Labels and evaluation panels can change between milestones.*

| Policy | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Supervised d1 | 100.0 | 14.0 | 10.3 | 11.3 | 15.5% | 18.0% | 87.1% |
| Random head | 100.0 | 21.0 | 10.3 | 12.0 | 21.8% | 22.8% | 87.2% |
| No request | 100.0 | 14.3 | 7.7 | 7.7 | 15.2% | 18.3% | 87.4% |
| Shuffled request | 100.0 | 15.3 | 7.7 | 7.7 | 15.8% | 19.0% | 87.4% |
| Rotated layers | 100.0 | 4.7 | 67.3 | 199.7 | 32.7% | 31.0% | 75.3% |
| Numerical only | 100.0 | 19.0 | 13.0 | 20.0 | 20.7% | 22.3% | 86.7% |

| Contrast | Δ strict [95%] | Δ harmful [95%] | Δ lost [95%] |
| --- | ---: | ---: | ---: |
| Supervised d1 − Random head | -7.0 [-12.7, -1.3] | +0.0 [-5.0, +5.0] | -0.7 [-7.3, +5.7] |
| Supervised d1 − Numerical only | -5.0 [-11.7, +1.7] | -2.7 [-8.0, +2.7] | -8.7 [-19.7, +1.0] |
| Supervised d1 − No request | -0.3 [-4.3, +3.7] | +2.7 [+1.0, +4.7] | +3.7 [+1.3, +6.7] |
| Supervised d1 − Shuffled request | -1.3 [-6.0, +3.0] | +2.7 [-1.0, +6.7] | +3.7 [-0.7, +8.3] |
| Supervised d1 − Rotated layers | +9.3 [+3.3, +16.0] | -57.0 [-68.0, -46.3] | -188.3 [-229.0, -149.7] |

![Phase 20 · Does pretrained d1 contribute? · 1](figures/20-1.png)

Source: master notebook, cells 144–145 (one-based). [Date provenance](README.md#dates).
