[All phases](README.md) · Milestone 5 · Phase 55

# When should the controller abstain?

The threshold maximizes validation reward on 80 edit requests and 20 already-correct reversals of validation facts. Reward adds two for strict success, subtracts 1.35 for harm, 0.255 per lost neighbor and 0.06 per edit. The clean counts are in-sample. K accepted just 3.3 of 200 requests on average. The lower damage count at that threshold came with almost no coverage. The last table shows the largest ranked prefix with at most ten harmful edits on the test data. That retrospective cutoff is unavailable at deployment.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M4 full trace | 14.0 | 3.3 | 6.3 | 15.3 | 5.8% | 13.8% | 85.3% | 63.2% |
| B · M4 activations | 114.3 | 25.0 | 32.3 | 63.7 | 34.2% | 34.3% | 82.5% | 59.1% |
| C · Fixed layer 0 | 170.0 | 34.0 | 35.0 | 58.0 | 43.0% | 39.0% | 83.1% | 59.1% |
| D · Numeric graph | 2.3 | 0.3 | 2.0 | 3.7 | 1.2% | 11.2% | 86.0% | 63.3% |
| E · Structure | 39.7 | 10.7 | 11.0 | 23.0 | 13.0% | 20.7% | 84.9% | 61.8% |
| F · Weights | 42.3 | 10.7 | 13.3 | 25.3 | 13.5% | 20.8% | 84.7% | 61.9% |
| G · Activations | 28.0 | 6.7 | 11.7 | 28.3 | 10.3% | 19.8% | 84.5% | 62.2% |
| H · Gradients | 53.7 | 11.3 | 11.7 | 23.0 | 14.5% | 21.0% | 84.9% | 61.6% |
| I · Interventions | 22.0 | 5.3 | 6.7 | 14.7 | 7.5% | 16.2% | 85.4% | 62.8% |
| J · Interference | 3.3 | 1.0 | 1.3 | 3.7 | 1.3% | 11.7% | 86.0% | 63.4% |
| K · Graph + feedback | 3.3 | 0.3 | 0.7 | 1.3 | 0.7% | 10.8% | 86.1% | 63.6% |
| L · Random + feedback | 1.3 | 0.3 | 0.0 | 0.0 | 0.3% | 10.7% | 86.2% | 63.5% |

| Validation | Already correct edited /20 | All requests edited /100 |
| --- | ---: | ---: |
| A · M4 full trace | 5.0 | 10.3 |
| B · M4 activations | 9.7 | 54.3 |
| C · Fixed layer 0 | 20.0 | 88.0 |
| D · Numeric graph | 1.0 | 1.7 |
| E · Structure | 3.3 | 20.0 |
| F · Weights | 4.0 | 19.7 |
| G · Activations | 2.7 | 11.7 |
| H · Gradients | 4.3 | 25.0 |
| I · Interventions | 3.0 | 12.0 |
| J · Interference | 0.0 | 0.7 |
| K · Graph + feedback | 0.7 | 2.7 |
| L · Random + feedback | 0.0 | 0.0 |

| Observed ≤10 harmful | Edits | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: | ---: |
| A · M4 full trace | 20.3 | 3.3 | 10.0 | 25.3 |
| B · M4 activations | 22.3 | 5.7 | 10.0 | 23.0 |
| C · Fixed layer 0 | 26.0 | 7.0 | 10.0 | 16.0 |
| D · Numeric graph | 22.7 | 5.0 | 10.0 | 21.7 |
| E · Structure | 30.0 | 7.7 | 10.0 | 21.3 |
| F · Weights | 21.3 | 4.0 | 10.0 | 23.0 |
| G · Activations | 22.0 | 4.7 | 10.0 | 24.0 |
| H · Gradients | 31.3 | 7.3 | 10.0 | 20.0 |
| I · Interventions | 27.0 | 6.7 | 10.0 | 21.7 |
| J · Interference | 23.7 | 4.7 | 10.0 | 25.0 |
| K · Graph + feedback | 37.3 | 7.3 | 10.0 | 22.0 |
| L · Random + feedback | 50.7 | 7.7 | 10.0 | 19.7 |

![Phase 55 · When should the controller abstain? · 1](figures/55-1.png)

Source: master notebook, cells 238–239 (one-based). [Date provenance](README.md#dates).
