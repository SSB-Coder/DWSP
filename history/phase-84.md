[All phases](README.md) · Milestone 9 · Phase 84

# Matched editing methods

All eight methods were forced to edit the same 200 presampled requests. Controllers average three seeds. Fine-tuning uses six normalized gradient steps at layer 18. LoRA fits a rank-four update for six steps. The rank-one editor fits a residual at layer 18 with two local guards. The distributed variant shares that residual over layers 14, 16 and 18 and recomputes the keys. These last two are local adaptations inspired by ROME and MEMIT. They omit the original global covariance estimation and mass-edit solve.

The distributed adaptation produced more strict successes than F (33.5% versus 19.0%) and more harmful edits (53.0% versus 23.2%). The two gradient baselines favored the target on every source and rephrase while losing an initially correct neighbor on 197 of 200 subjects. Those results apply to these settings only.

Every comparison uses the identical 18-prompt scoring batch. The comparator fit times include thermal holds and exclude scoring. The distributed timing includes the shared residual fit. Update L2 combines the actual BF16 deltas across affected matrices. These methods have different optimization costs, supervision and support sizes.

*Historical record. Labels and evaluation panels can change between milestones.*

| Method | Strict | Harm | Source | Rephrase | Nearby | CF+ | Update L2 | Entries (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unedited | 0.0% | 0.0% | 0.0% | 6.0% | 90.1% | 64.6% | 0 | 0 |
| A   Earlier policy | 20.2% | 21.2% | 44.3% | 38.7% | 85.1% | 54.9% | 0.90 | 2.92 |
| E   Calibrated | 18.8% | 20.8% | 42.8% | 36.0% | 85.6% | 55.7% | 0.87 | 2.81 |
| F   Pretrained | 19.0% | 23.2% | 44.5% | 37.5% | 85.1% | 55.2% | 0.89 | 2.86 |
| G   Random init. | 14.3% | 22.5% | 39.7% | 31.8% | 84.7% | 55.4% | 0.83 | 2.97 |
| Fine-tuning | 1.0% | 98.5% | 100.0% | 100.0% | 1.1% | 1.8% | 0.80 | 9.16 |
| LoRA | 1.0% | 98.5% | 100.0% | 100.0% | 0.0% | 0.0% | 7.78 | 12.50 |
| Rank-one | 28.0% | 54.5% | 91.0% | 80.5% | 73.4% | 36.9% | 1.09 | 10.73 |
| Distributed | 33.5% | 53.0% | 92.0% | 84.5% | 75.0% | 34.4% | 0.64 | 24.88 |

| F minus method, points | Strict (95% CI) | Harmful (95% CI) | Method median fit + apply (s) |
| --- | ---: | ---: | ---: |
| Fine-tuning | +18.00 [+13.50, +22.67] | -75.33 [-80.17, -70.50] | 1.44 |
| LoRA | +18.00 [+13.50, +22.67] | -75.33 [-80.17, -70.50] | 1.33 |
| Rank-one | -9.00 [-16.17, -1.83] | -31.33 [-37.83, -24.83] | 3.49 |
| Distributed | -14.50 [-21.83, -7.17] | -29.83 [-36.33, -23.50] | 5.44 |

![Phase 84 · Matched editing methods · 1](figures/84-1.png)

Source: master notebook, cells 333–334 (one-based). [Date provenance](README.md#dates).
