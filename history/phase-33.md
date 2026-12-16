[All phases](README.md) · Milestone 3 · Phase 33

# What changed after online feedback?

G continued from F. H continued from its randomly initialized counterpart after identical supervised training. Each received 96 fresh feedback steps per seed on the same training subjects, for 576 online actions. Each step sampled an action, applied it to Qwen, measured the reward and restored Qwen. The gradient update used the reward relative to the predicted outcome plus supervised feedback on the five prediction targets.

The selected G minus F difference in strict successes was **-2.0 [-5.7, +1.3]** per 100 edits. G minus H was **-9.0 [-14.0, -4.7]**. Both intervals for the change in strict success and harm from F to G include zero. The first comparison tests the additional feedback schedule. The second compares decision-head initialization after training. The random control shares the pretrained request encoder.

*Historical record. Labels and evaluation panels can change between milestones.*
