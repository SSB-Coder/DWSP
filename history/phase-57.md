[All phases](README.md) · Milestone 5 · Phase 57

# General ability, reproducibility and conclusion

Each version received the same 70 fresh MMLU-Pro questions covering 14 subjects after each of three independent edits at seed 2101. The 210 responses reuse questions. BoolQ measures the decision heads on all 3,270 validation items. C and D bypass d1. The unmodified head scored 2409 and K scored 2406. The original BoolQ validation split is reused across milestones.

In a separate process 72/72 sampled edits reproduced the before and after scores and change statistics exactly. The check covers six requests per version at the first seed. We did not test cumulative editing or long-term retention.

*Historical record. Labels and evaluation panels can change between milestones.*

| Model | MMLU-Pro /210 | Δ pp | Lost | Gained | Unique losses | BoolQ /3270 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 69 | +0.00 | 0 | 0 | 0 | 2409 |
| A · M4 full trace | 67 | -0.95 | 6 | 4 | 2 | 2412 |
| B · M4 activations | 71 | +0.95 | 3 | 5 | 2 | 2428 |
| C · Fixed layer 0 | 67 | -0.95 | 6 | 4 | 3 | N/A |
| D · Numeric graph | 69 | +0.00 | 6 | 6 | 2 | N/A |
| E · Structure | 70 | +0.48 | 5 | 6 | 3 | 2404 |
| F · Weights | 71 | +0.95 | 3 | 5 | 2 | 2419 |
| G · Activations | 72 | +1.43 | 3 | 6 | 2 | 2418 |
| H · Gradients | 72 | +1.43 | 3 | 6 | 2 | 2415 |
| I · Interventions | 69 | +0.00 | 4 | 4 | 2 | 2396 |
| J · Interference | 72 | +1.43 | 3 | 6 | 1 | 2380 |
| K · Graph + feedback | 70 | +0.48 | 2 | 3 | 2 | 2406 |
| L · Random + feedback | 70 | +0.48 | 2 | 3 | 1 | 2074 |

| K · primary version | Target | Measured | Result |
| --- | ---: | ---: | ---: |
| Strict / 100 | ≥ 30 | 15.7 | Missed |
| Harmful / 100 | ≤ 15 | 31.7 | Missed |
| Neighbors lost | ≤ 20 | 64.0 | Missed |
| Intervention rank correlation | ≥ 0.70 | 0.444 | Missed |
| Strict AUROC | ≥ 0.80 | 0.590 | Missed |
| Harm AUROC | ≥ 0.80 | 0.544 | Missed |
| zsRE strict / 50 | ≥ 10 | 0.0 | Missed |
| K minus L strict | 95% lower bound > 0 | -0.7 [-6.0, +4.3] | Missed |

![Phase 57 · General ability, reproducibility and conclusion · 1](figures/57-1.png)

Source: master notebook, cells 242–243 (one-based). [Date provenance](README.md#dates).
