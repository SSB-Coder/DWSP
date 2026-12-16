[All phases](README.md) · Milestone 3 · Phase 32

# Learning from successful and harmful actions

E and F used a pretrained d1 decision head. We trained an otherwise matched randomly initialized head as the starting point for H. Each used the same three seeds, 12 epochs, randomly ordered minibatches, a preference loss, outcome prediction and imitation of successful controls. We oversampled repeated interventions. The inaction alternative was included during preference training. A decreasing training loss alone cannot establish generalization.

We scored each policy’s actual proposal on 32 development requests and 12 clean controls. Six validation subjects occur with both request directions, so these 44 observations cover 38 subjects. The validation cutoff maximized two points per strict success, minus one per harmful edit, 0.18 per lost neighbor and 0.06 per action. Ties favored fewer actions. The tags combine the version letter and seed. Kept includes the clean controls. The fixed-budget test below uses the ordering of test scores independently of this cutoff.

*Historical record. Labels and evaluation panels can change between milestones.*

| Policy | Strict / 32 | Harmful / 32 | Cutoff | Kept / 44 | Clean edits / 12 | Dev reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A2101 | 4 | 5 | 0.132 | 5 | 0 | +3.70 |
| A2107 | 5 | 6 | 0.557 | 2 | 1 | +1.88 |
| A2111 | 3 | 5 | 0.231 | 6 | 0 | +2.46 |
| B2101 | 5 | 5 | 0.016 | 34 | 11 | +3.06 |
| B2107 | 6 | 5 | -0.020 | 37 | 12 | +4.34 |
| B2111 | 4 | 4 | 0.116 | 22 | 10 | +1.96 |
| C2101 | 4 | 5 | 9.250 | 0 | 0 | +0.00 |
| D2101 | 5 | 5 | 0.299 | 19 | 8 | +2.50 |
| D2107 | 6 | 5 | 0.032 | 33 | 9 | +4.94 |
| D2111 | 5 | 5 | 0.166 | 18 | 7 | +2.38 |
| E2101 | 5 | 6 | 0.065 | 14 | 2 | +1.98 |
| E2107 | 5 | 5 | -0.085 | 21 | 0 | +3.02 |
| E2111 | 6 | 4 | 0.011 | 36 | 8 | +6.30 |
| F2101 | 6 | 7 | -0.068 | 35 | 7 | +1.92 |
| F2107 | 6 | 2 | -0.009 | 31 | 6 | +7.60 |
| F2111 | 4 | 4 | 0.017 | 36 | 7 | +2.30 |
| G2101 | 3 | 4 | -0.002 | 11 | 1 | +1.34 |
| G2107 | 7 | 5 | -0.270 | 38 | 9 | +5.10 |
| G2111 | 5 | 4 | -0.075 | 31 | 5 | +5.78 |
| H2101 | 4 | 6 | 0.019 | 8 | 1 | +2.16 |
| H2107 | 4 | 7 | 0.059 | 12 | 4 | +0.56 |
| H2111 | 7 | 13 | 0.748 | 0 | 0 | +0.00 |

![Phase 32 · Learning from successful and harmful actions · 1](figures/32-1.png)

Source: master notebook, cells 176–177 (one-based). [Date provenance](README.md#dates).
