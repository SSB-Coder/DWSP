[All phases](README.md) · Milestone 4 · Phase 41

# What did the controllers change?

A decision ranks 24 layers and predicts the matrix, strength, channel gates, density and blending controls. Two revisions use the model’s own outcome estimates. The executor uses Qwen gradients and reference prompts to construct a low-rank update. Counts of changed entries and norms describe selected edits. The layer plot covers all proposals. Examples are the first selected success and first damage case available for I at seed 2101.

*Historical record. Labels and evaluation panels can change between milestones.*

| Model | Proposals | Up | Layer 0 | Distinct layers | Mean Δ L2 | Mean entries (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Previous d1 | 600 | 22 | 424 | 6 | 0.947 | 7.89 |
| B · Previous random | 600 | 5 | 200 | 13 | 1.034 | 8.19 |
| C · Fixed layer 0 | 200 | 0 | 200 | 1 | 0.928 | 10.62 |
| D · Numerical + trace | 600 | 0 | 54 | 16 | 0.941 | 7.88 |
| E · Activations | 600 | 3 | 149 | 7 | 1.041 | 7.14 |
| F · Add logits | 600 | 6 | 115 | 8 | 1.005 | 7.06 |
| G · Full trace | 600 | 1 | 79 | 9 | 1.028 | 7.22 |
| H · Interventions | 600 | 0 | 142 | 9 | 1.009 | 7.82 |
| I · d1 + feedback | 600 | 3 | 216 | 9 | 0.925 | 7.93 |
| J · Random + feedback | 600 | 4 | 272 | 10 | 1.105 | 7.98 |

| Subject | ID | Outcome | Matrix | Scale | Entries | Rephrase gap | Lost | P(strict) | P(harm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vukov Spomenik | 11427 | Strict | 9 down | 1.019 | 8,028,477 | -6.69 → +0.81 | 0 | 1.5% | 0.9% |
| BBeB | 13514 | Harm | 2 down | 0.836 | 8,198,720 | +0.81 → +4.56 | 1 | 10.1% | 2.9% |

![Phase 41 · What did the controllers change? · 1](figures/41-1.png)

Source: master notebook, cells 202–203 (one-based). [Date provenance](README.md#dates).
