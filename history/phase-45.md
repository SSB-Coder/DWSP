[All phases](README.md) · Milestone 4 · Phase 45

# General ability, replay and the verdict

We scored the same 70 MMLU-Pro questions across 14 subjects under three separate edits per controller, using seed 2101. Each edit was restored before the next one. The 210 responses share questions. I retained every correct MMLU-Pro answer on these three edits. The sample is too small to rule out damage elsewhere. BoolQ covers all 3,270 validation examples for the applicable d1 heads. C and D bypass d1. In a separate process 60/60 sampled edits reproduced the original scores, edited scores and change statistics exactly. The test does not measure accumulated edits or long-term retention.

*Historical record. Labels and evaluation panels can change between milestones.*

| Model | MMLU-Pro /210 | Δ pp | Lost | Gained | Unique losses | BoolQ /3270 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 69 | +0.00 | 0 | 0 | 0 | 2409 |
| A · Previous d1 | 69 | +0.00 | 0 | 0 | 0 | 2420 |
| B · Previous random | 70 | +0.48 | 0 | 1 | 0 | 2023 |
| C · Fixed layer 0 | 67 | -0.95 | 2 | 0 | 2 | N/A |
| D · Numerical + trace | 68 | -0.48 | 1 | 0 | 1 | N/A |
| E · Activations | 69 | +0.00 | 0 | 0 | 0 | 2428 |
| F · Add logits | 68 | -0.48 | 1 | 0 | 1 | 2423 |
| G · Full trace | 67 | -0.95 | 2 | 0 | 2 | 2395 |
| H · Interventions | 68 | -0.48 | 1 | 0 | 1 | 2421 |
| I · d1 + feedback | 69 | +0.00 | 0 | 0 | 0 | 2412 |
| J · Random + feedback | 67 | -0.95 | 2 | 0 | 2 | 2011 |

| I · primary version | Target | Measured | Result |
| --- | ---: | ---: | ---: |
| Strict / 100 | ≥ 40 | 13.0 | Missed |
| Harmful / 100 | ≤ 10 | 30.3 | Missed |
| Neighbors lost | ≤ 15 | 47.3 | Missed |
| Partial AUROC at 23 layers | ≥ 0.80 | 0.974 | Met |
| Intervention rank correlation | ≥ 0.50 | 0.537 | Met |
| Strict AUROC | ≥ 0.75 | 0.669 | Missed |
| Harm AUROC | ≥ 0.80 | 0.561 | Missed |
| zsRE strict / 50 | ≥ 15 | 0.0 | Missed |
| MMLU-Pro change | ≥ −1 pp | +0.00 pp | Met |
| I minus J strict | 95% lower bound > 0 | +3.3 [-1.3, +8.0] | Missed |

![Phase 45 · General ability, replay and the verdict · 1](figures/45-1.png)

Source: master notebook, cells 210–211 (one-based). [Date provenance](README.md#dates).
