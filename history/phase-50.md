[All phases](README.md) · Milestone 5 · Phase 50

# Which weights did the policies edit?

The controller ranks layers and sets matrix choice, channel gates, direction controls, strength and density. A fixed executor uses Qwen gradients and reference examples to construct the update. The graph describes down-projection channels even when the final policy selects an up projection. We measured and reversed each edit independently. Layer counts cover all proposals. Change norms and changed entries cover selected edits. Examples show the first selected success and first harmful edit available for K at seed 2101.

*Historical record. Labels and evaluation panels can change between milestones.*

| Model | Proposals | Up | Layer 0 | Distinct layers | Mean Δ L2 | Mean entries (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M4 full trace | 600 | 8 | 198 | 8 | 0.921 | 7.93 |
| B · M4 activations | 600 | 4 | 118 | 6 | 1.055 | 7.12 |
| C · Fixed layer 0 | 200 | 0 | 200 | 1 | 0.928 | 10.66 |
| D · Numeric graph | 600 | 0 | 84 | 16 | 0.957 | 8.10 |
| E · Structure | 600 | 0 | 124 | 10 | 0.970 | 7.30 |
| F · Weights | 600 | 0 | 82 | 9 | 0.971 | 7.33 |
| G · Activations | 600 | 1 | 93 | 9 | 0.999 | 7.15 |
| H · Gradients | 600 | 1 | 107 | 9 | 0.967 | 7.25 |
| I · Interventions | 600 | 0 | 134 | 10 | 0.958 | 7.20 |
| J · Interference | 600 | 0 | 77 | 11 | 1.008 | 7.21 |
| K · Graph + feedback | 600 | 1 | 172 | 10 | 1.100 | 7.54 |
| L · Random + feedback | 600 | 1 | 209 | 9 | 1.106 | 7.39 |

| Subject | ID | Outcome | Matrix | Scale | Entries | Rephrase gap | Lost | P(strict) | P(harm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bruno Tabacci | 21593 | Strict | 1 down | 0.719 | 7,628,439 | -1.94 → +2.31 | 0 | 1.9% | 0.7% |
| Google Checkout | 9538 | Harm | 2 down | 0.657 | 7,788,907 | -6.81 → +2.00 | 1 | 1.8% | 1.0% |

![Phase 50 · Which weights did the policies edit? · 1](figures/50-1.png)

Source: master notebook, cells 228–229 (one-based). [Date provenance](README.md#dates).
