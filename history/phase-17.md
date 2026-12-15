[All phases](README.md) · Milestone 1 · Phase 17

# Direct control

**d1 took control of the layer and update parameters**

The redesign fed 36 measurements per layer and a request representation into d1’s two decision-transformer blocks. Its native scorer ranked 24 layers. A linear readout set eight input-group scores, direction controls and a continuous strength. A fixed executor formed the rank-one update using Qwen activations and gradients, reduced overlap with two visible references and suppressed two blocks of 768 inputs when gating was enabled.

Training used 1,600 trials on 400 earlier subjects, plus 320 validation trials and 240 diagnostic trials. Sixteen supervised epochs trained the head and rank-eight adaptation. Six offline bandit epochs then favored actions with higher observed rewards. Each test decision preceded hidden evaluation.

In the old generator, equalizing activation and gradient norms reduced layer-0 choices from 80/80 to 37/80. The new supervised E chose layer 0 on 90/200 test subjects. After reinforcement, F chose it on 133/200. Removing request context changed nine choices. Layer concentration persisted.

*Historical record. Labels and evaluation panels can change between milestones.*
