[All phases](README.md) · Milestone 2 · Phase 27

# How much confidence do we have?

The 95% paired bootstrap resamples 200 subjects together across policies 5,000 times and holds the decisions fixed. We average within subject across the three trained seeds first. Intervals reflect subject variation, with no multiplicity correction. Seed rows expose training variation separately. Skipped subjects contribute zero edit events. A resample can contain a different number of selected cases.

A fresh Qwen load reproduced **30 of 30** saved measurements exactly, including change statistics. As a separate implementation check, the optimized scoring batch differed from the earlier batching by at most 0.1250 log-probability units over five original CounterFact cases, with 0 preference changes across 50 margins. Each primary comparison used identical batching before and after its edit. Repeated measurements do not expand the test set.

| Outcome | Target | Observed | Status |
| --- | ---: | ---: | ---: |
| CounterFact strict / 100 | ≥ 40 | 14.0 | Missed |
| Harmful / 100 | ≤ 10 | 10.3 | Missed |
| zsRE strict / 50 | ≥ 15 | 0.0 | Missed |
| MMLU-Pro change | ≥ −1 pp | -1.43 pp | Missed |

The three edit targets use the mean across the selected training method’s seeds. The capability target uses the first seed only. The control comparisons and the small MMLU-Pro sample limit the conclusions.

*Historical record. Labels and evaluation panels can change between milestones.*

| Contrast | Δ strict [95%] | Δ harmful [95%] | Δ lost [95%] |
| --- | ---: | ---: | ---: |
| Supervised d1 − Random head | -7.0 [-12.7, -1.3] | +0.0 [-5.0, +5.0] | -0.7 [-7.3, +5.7] |
| Supervised d1 − Numerical only | -5.0 [-11.7, +1.7] | -2.7 [-8.0, +2.7] | -8.7 [-19.7, +1.0] |
| Supervised d1 − No request | -0.3 [-4.3, +3.7] | +2.7 [+1.0, +4.7] | +3.7 [+1.3, +6.7] |
| Supervised d1 − Shuffled request | -1.3 [-6.0, +3.0] | +2.7 [-1.0, +6.7] | +3.7 [-0.7, +8.3] |
| Supervised d1 − Rotated layers | +9.3 [+3.3, +16.0] | -57.0 [-68.0, -46.3] | -188.3 [-229.0, -149.7] |
| Supervised d1 − 36 features | -3.7 [-8.0, +0.7] | -1.7 [-5.0, +1.3] | -1.7 [-5.3, +1.7] |
| Offline bandit − Supervised d1 | +1.0 [-4.0, +6.0] | -4.0 [-8.3, -0.7] | -4.7 [-9.3, -0.7] |
| Preservation − Supervised d1 | -0.3 [-5.7, +5.0] | -3.3 [-8.0, +1.3] | -4.0 [-9.3, +1.0] |
| Online bandit − Supervised d1 | -1.7 [-5.0, +1.7] | -4.7 [-8.7, -1.0] | -5.0 [-9.3, -1.0] |
| Supervised d1 − Previous F | -4.0 [-11.3, +3.3] | -3.7 [-11.3, +3.7] | -10.7 [-24.3, +1.0] |

| Method | Seed | Strict | Harmful | Lost | zsRE strict |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supervised d1 | 2101 | 15 | 10 | 10 | 0 |
| Supervised d1 | 2107 | 17 | 13 | 16 | 0 |
| Supervised d1 | 2111 | 10 | 8 | 8 | 0 |
| Random head | 2101 | 21 | 7 | 8 | — |
| Random head | 2107 | 22 | 10 | 12 | — |
| Random head | 2111 | 20 | 14 | 16 | — |
| No request | 2101 | 15 | 8 | 8 | — |
| No request | 2107 | 17 | 9 | 9 | — |
| No request | 2111 | 11 | 6 | 6 | — |
| Shuffled request | 2101 | 14 | 10 | 10 | — |
| Shuffled request | 2107 | 19 | 7 | 7 | — |
| Shuffled request | 2111 | 13 | 6 | 6 | — |
| Rotated layers | 2101 | 3 | 70 | 218 | — |
| Rotated layers | 2107 | 6 | 74 | 226 | — |
| Rotated layers | 2111 | 5 | 58 | 155 | — |
| Numerical only | 2101 | 22 | 10 | 12 | — |
| Numerical only | 2107 | 17 | 14 | 26 | — |
| Numerical only | 2111 | 18 | 15 | 22 | — |
| 36 features | 2101 | 17 | 12 | 14 | — |
| 36 features | 2107 | 18 | 10 | 10 | — |
| 36 features | 2111 | 18 | 14 | 15 | — |
| Offline bandit | 2101 | 14 | 8 | 9 | 0 |
| Offline bandit | 2107 | 20 | 6 | 6 | 0 |
| Offline bandit | 2111 | 11 | 5 | 5 | 0 |
| Preservation | 2101 | 12 | 8 | 8 | 0 |
| Preservation | 2107 | 16 | 10 | 11 | 0 |
| Preservation | 2111 | 13 | 3 | 3 | 0 |
| Online bandit | 2101 | 10 | 2 | 2 | 0 |
| Online bandit | 2107 | 20 | 5 | 5 | 0 |
| Online bandit | 2111 | 7 | 10 | 12 | 0 |

![Phase 27 · How much confidence do we have? · 1](figures/27-1.png)

Source: master notebook, cells 158–159 (one-based). [Date provenance](README.md#dates).
