[All phases](README.md) · Milestone 5 · Phase 54

# Does the right wiring matter?

Keeping K’s adapters and the original request fixed, we permuted destination identities with a common random permutation or replaced edges with self-links. We also removed messages or request context for sensitivity checks. Selection changes count both entries and exits in the top 100. Layer changes cover all 200 requests.

On 50 preselected subjects we applied all three sets of proposals across all seeds. Scrambling changed the preferred layer for an average of 78.7 of 200 subjects. Intact edges cost 5.7 more neighboring answers than scrambled edges on the forced panel. This directly checks construction at fixed coverage. It does not retrain the controls or establish whether different edge patterns would help after refitting. Intervals use 5,000 paired resamples of the same subjects.

*Historical record. Labels and evaluation panels can change between milestones.*

| Input to K | Layer changes /200 | Selection changes /200 | Absolute dose control shift |
| --- | ---: | ---: | ---: |
| scramble | 78.667 | 33.333 | 0.151 |
| isolated | 81.667 | 42.667 | 0.145 |
| zero | 70.667 | 32.667 | 0.148 |
| no request | 53.667 | 48.667 | 0.119 |

| Same 50 subjects | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: |
| intact | 8.0 | 11.7 | 23.3 |
| scramble | 7.0 | 10.3 | 17.7 |
| isolated | 7.3 | 11.3 | 21.7 |

| Paired difference | Strict [95%] | Harmful [95%] | Lost [95%] |
| --- | ---: | ---: | ---: |
| Intact minus scramble | +1.0 [-0.3, +2.3] | +1.3 [-0.7, +3.3] | +5.7 [+0.7, +11.3] |
| Intact minus isolated | +0.7 [+0.0, +1.7] | +0.3 [-1.3, +2.0] | +1.7 [-2.7, +6.3] |

![Phase 54 · Does the right wiring matter? · 1](figures/54-1.png)

Source: master notebook, cells 236–237 (one-based). [Date provenance](README.md#dates).
