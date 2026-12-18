[All phases](README.md) · Milestone 6 · Phase 59

# What changed with query-specific graphs?

We recorded 650 fresh traces. First-token replay without a cache agreed with cached generation on 644 cases. We kept all discrepancies. Mean relative trace quantization error was 2.0%. This check is separate from the edit reload checks.

The dynamic graph uses 32 groups per layer, or 768 nodes. Each group uses four unedited measurements of source, subject, reference energy and signed overlap. Its four nearest groups in the next layer replace the previous uniform structural messages. The five other graph relations stay fixed. I, M and N receive this graph. The controller still ranks layers. Sparse variants also score individual groups.

All controls use the same 50 forced requests per seed. The 384-node control pools adjacent pairs. Permutation shuffles the dynamic destinations. Off removes all messages. BeforeM and beforeN precede feedback. The reference for differences and layer switches is M, except for beforeN which is compared with N. Intervals resample the same subjects 5,000 times. These controls change inference inputs without retraining.

*Historical record. Labels and evaluation panels can change between milestones.*

| Mode | Strict / 50 | Harmful | Lost | Layer switches | Full − mode strict, 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| M | 12.0 | 9.0 | 16.0 | 0.0 | 0.0 [0.0, 0.0] |
| 384 | 11.3 | 10.0 | 18.7 | 2.7 | +0.7 [-0.7, +2.0] |
| static | 10.7 | 9.7 | 15.3 | 11.7 | +1.3 [-0.3, +3.3] |
| permute | 11.0 | 10.0 | 17.7 | 4.3 | +1.0 [-0.7, +2.7] |
| off | 10.3 | 8.3 | 11.7 | 23.3 | +1.7 [-0.7, +4.0] |
| beforeM | 10.3 | 14.3 | 23.0 | 15.3 | +1.7 [-0.7, +4.0] |
| N | 9.7 | 13.7 | 26.3 | 33.7 | +2.3 [-0.7, +5.7] |
| beforeN | 9.7 | 15.0 | 26.7 | 16.0 | 0.0 [-2.7, +2.7] |

![Phase 59 · What changed with query-specific graphs? · 1](figures/59-1.png)

Source: master notebook, cells 254–255 (one-based). [Date provenance](README.md#dates).
