[All phases](README.md) · Milestone 5 · Phase 48

# What changed after a group was suppressed?

We separately zeroed the eight groups at the last prompt token on eight training subjects per layer. Each batch had two unmodified rows for an equality check. The causal graph uses the mean relative change in downstream MLP inputs. It can include indirect effects through other layers. The last layer has no downstream MLP. Its groups can still change the answer.

The left plot shows the change in the logit gap between requested and original first tokens. We report absolute magnitudes, so a large effect can help or hurt. A zero means no change at the measurement precision.

*Historical record. Labels and evaluation panels can change between milestones.*

| Suppressed layer | Tests | Mean absolute gap change | 90th percentile | Zero effect |
| --- | ---: | ---: | ---: | ---: |
| 0 | 64 | 0.052 | 0.116 | 19 |
| 1 | 64 | 0.062 | 0.125 | 21 |
| 2 | 64 | 0.071 | 0.156 | 16 |
| 3 | 64 | 0.122 | 0.272 | 14 |
| 4 | 64 | 0.107 | 0.294 | 13 |
| 5 | 64 | 0.099 | 0.188 | 8 |
| 6 | 64 | 0.097 | 0.188 | 10 |
| 7 | 64 | 0.070 | 0.181 | 16 |
| 8 | 64 | 0.083 | 0.156 | 11 |
| 9 | 64 | 0.080 | 0.156 | 6 |
| 10 | 64 | 0.106 | 0.294 | 13 |
| 11 | 64 | 0.054 | 0.125 | 10 |
| 12 | 64 | 0.083 | 0.188 | 18 |
| 13 | 64 | 0.113 | 0.219 | 8 |
| 14 | 64 | 0.144 | 0.334 | 8 |
| 15 | 64 | 0.171 | 0.334 | 4 |
| 16 | 64 | 0.133 | 0.303 | 12 |
| 17 | 64 | 0.177 | 0.375 | 7 |
| 18 | 64 | 0.154 | 0.294 | 4 |
| 19 | 64 | 0.131 | 0.272 | 8 |
| 20 | 64 | 0.148 | 0.303 | 8 |
| 21 | 64 | 0.155 | 0.312 | 5 |
| 22 | 64 | 0.157 | 0.312 | 5 |
| 23 | 64 | 0.432 | 1.013 | 3 |

![Phase 48 · What changed after a group was suppressed? · 1](figures/48-1.png)

Source: master notebook, cells 224–225 (one-based). [Date provenance](README.md#dates).
