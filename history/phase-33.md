[All phases](README.md) · Milestone 3 · Phase 33

# What changed after online feedback?

G continued from F. H continued from its randomly initialized counterpart after identical supervised training. Each received 96 fresh feedback steps per seed on the same training subjects, for 576 online actions. Each step sampled an action, applied it to Qwen, measured the reward and restored Qwen. The gradient update used the reward relative to the predicted outcome plus supervised feedback on the five prediction targets.

The selected G minus F difference in strict successes was **-2.0 [-5.7, +1.3]** per 100 edits. G minus H was **-9.0 [-14.0, -4.7]**. Both intervals for the change in strict success and harm from F to G include zero. The first comparison tests the additional feedback schedule. The second compares decision-head initialization after training. The random control shares the pretrained request encoder.

*Historical record. Labels and evaluation panels can change between milestones.*

| Model | Seed | Actions | Strict | Harmful | Up | Mean reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G | 2101 | 96 | 15 | 35 | 9 | -0.236 |
| G | 2107 | 96 | 10 | 41 | 12 | -0.492 |
| G | 2111 | 96 | 16 | 35 | 8 | -0.281 |
| H | 2101 | 96 | 10 | 38 | 7 | -0.407 |
| H | 2107 | 96 | 12 | 40 | 9 | -0.416 |
| H | 2111 | 96 | 21 | 33 | 6 | -0.135 |

| Contrast | Strict Δ [95%] | Harmful Δ [95%] | Lost Δ [95%] |
| --- | ---: | ---: | ---: |
| G − F | -2.0 [-5.7, +1.3] | -2.3 [-6.3, +1.3] | -4.3 [-13.7, +4.3] |
| G − H | -9.0 [-14.0, -4.7] | -10.0 [-17.0, -3.0] | -28.7 [-47.7, -11.3] |
| F − E | -1.0 [-4.3, +2.0] | +1.0 [-2.3, +4.7] | +2.7 [-4.7, +11.0] |
| G − A | +0.3 [-4.0, +4.3] | -0.3 [-6.0, +5.3] | -1.0 [-18.3, +15.3] |

![Phase 33 · What changed after online feedback? · 1](figures/33-1.png)

Source: master notebook, cells 178–179 (one-based). [Date provenance](README.md#dates).
