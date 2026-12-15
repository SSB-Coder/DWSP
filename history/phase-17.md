[All phases](README.md) · Milestone 1 · Phase 17

# Direct control

**d1 took control of the layer and update parameters**

The redesign fed 36 measurements per layer and a request representation into d1’s two decision-transformer blocks. Its native scorer ranked 24 layers. A linear readout set eight input-group scores, direction controls and a continuous strength. A fixed executor formed the rank-one update using Qwen activations and gradients, reduced overlap with two visible references and suppressed two blocks of 768 inputs when gating was enabled.

Training used 1,600 trials on 400 earlier subjects, plus 320 validation trials and 240 diagnostic trials. Sixteen supervised epochs trained the head and rank-eight adaptation. Six offline bandit epochs then favored actions with higher observed rewards. Each test decision preceded hidden evaluation.

In the old generator, equalizing activation and gradient norms reduced layer-0 choices from 80/80 to 37/80. The new supervised E chose layer 0 on 90/200 test subjects. After reinforcement, F chose it on 133/200. Removing request context changed nine choices. Layer concentration persisted.

*Historical record. Labels and evaluation panels can change between milestones.*

| Phase 16 generator intervention | Layer 0 choices out of 80 |
|---|---:|
| Intact | 80 |
| No d1 context | 80 |
| Equal layer position | 80 |
| Equal weight norm | 80 |
| Equal activation and gradient norms | 37 |
| Equal alignment and overlap | 80 |
| All network inputs equal across layers | 17 |

| Policy | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ | KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 0 | 0 | 0.0% | 9.0% | 86.8% | 62.2% | 0.000 |
| A | 100 | 27 | 41 | 70 | 42.0% | 39.0% | 82.4% | 49.3% | 0.075 |
| B | 100 | 15 | 20 | 38 | 20.5% | 22.5% | 84.8% | 58.4% | 0.111 |
| C | 100 | 17 | 26 | 50 | 22.5% | 26.0% | 83.9% | 54.9% | 0.169 |
| D | 100 | 14 | 24 | 44 | 22.0% | 24.0% | 84.3% | 55.5% | 0.154 |
| E | 100 | 15 | 23 | 41 | 22.0% | 23.0% | 84.5% | 55.8% | 0.149 |
| F | 100 | 15 | 17 | 32 | 21.5% | 21.0% | 85.1% | 58.4% | 0.107 |
| G | 100 | 8 | 18 | 27 | 15.0% | 17.5% | 85.3% | 59.8% | 0.080 |
| S | 100 | 7 | 74 | 243 | 42.5% | 34.5% | 71.6% | 44.9% | 0.185 |
| H | 100 | 18 | 25 | 51 | 23.0% | 24.0% | 83.9% | 56.9% | 0.153 |
| I | 100 | 20 | 36 | 67 | 26.5% | 28.0% | 82.9% | 54.6% | 0.194 |

### At the validation cutoffs

| Policy | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ | KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 0 | 0 | 0.0% | 9.0% | 86.8% | 62.2% | 0.000 |
| A | 112 | 31 | 45 | 78 | 46.5% | 43.0% | 81.9% | 48.4% | 0.079 |
| B | 95 | 14 | 17 | 35 | 19.5% | 21.0% | 84.9% | 58.8% | 0.103 |
| C | 102 | 18 | 26 | 50 | 23.0% | 27.0% | 83.9% | 54.7% | 0.171 |
| D | 102 | 15 | 24 | 44 | 22.5% | 25.0% | 84.3% | 55.3% | 0.155 |
| E | 102 | 16 | 23 | 41 | 22.5% | 24.0% | 84.5% | 55.6% | 0.150 |
| F | 90 | 13 | 14 | 28 | 18.5% | 20.0% | 85.3% | 58.6% | 0.099 |
| G | 93 | 7 | 17 | 26 | 14.0% | 17.0% | 85.4% | 59.8% | 0.075 |
| S | 90 | 7 | 66 | 228 | 38.0% | 32.5% | 72.5% | 46.4% | 0.172 |
| H | 90 | 15 | 21 | 45 | 20.0% | 22.0% | 84.2% | 57.4% | 0.137 |
| I | 90 | 17 | 31 | 60 | 23.5% | 26.0% | 83.3% | 55.3% | 0.175 |

![Phase 17 · Direct control · 1](figures/17-1.png)

![Phase 17 · Direct control · 2](figures/17-2.png)

![Phase 17 · Direct control · 3](figures/17-3.png)

Source: master notebook, cells 109–115 (one-based). [Date provenance](README.md#dates).
