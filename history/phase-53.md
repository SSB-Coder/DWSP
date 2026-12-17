[All phases](README.md) · Milestone 5 · Phase 53

# Twelve versions on unseen CounterFact requests

Each controller selects 100 of the same 200 fresh CounterFact requests. Strict success requires preference for the requested answer on the source, a newly successful hidden wording and no previously correct neighbor lost out of eight. Harm counts edits losing at least one. Lost counts individual neighboring answers. Source, rephrase, neighbor and CounterFact+ percentages include all 200 requests, retaining baseline scores for skipped cases. CounterFact+ uses eight prefixed neighbors. After screening, 0 requests had positive source margins in the batched retest. We kept the fixed panel.

The primary comparison is K minus L. We resample subjects 5,000 times after averaging seeds. The remaining comparisons are exploratory. The K minus B difference was -9.0 [-16.0, -2.3] strict successes. Using A’s ranking with K’s proposed changes raised the mean to 21.0. This points to selection as one contributor to the shortfall. Exchanging selection and construction reuses measured proposals from the same seed. These requested changes may be counterfactual. A successful edit does not necessarily improve real-world accuracy.

*Historical record. Labels and evaluation panels can change between milestones.*

### Top 100 per version

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M4 full trace | 100.0 | 22.7 | 33.3 | 70.0 | 32.3% | 33.7% | 82.0% | 59.4% |
| B · M4 activations | 100.0 | 24.7 | 29.3 | 59.3 | 31.8% | 33.3% | 82.7% | 59.8% |
| C · Fixed layer 0 | 100.0 | 25.0 | 30.0 | 51.0 | 32.0% | 32.5% | 83.4% | 62.2% |
| D · Numeric graph | 100.0 | 25.0 | 35.7 | 83.7 | 35.0% | 38.5% | 81.2% | 57.3% |
| E · Structure | 100.0 | 23.7 | 28.7 | 63.0 | 30.5% | 34.5% | 82.4% | 58.8% |
| F · Weights | 100.0 | 22.0 | 35.3 | 73.3 | 33.2% | 35.5% | 81.9% | 58.4% |
| G · Activations | 100.0 | 20.3 | 32.7 | 74.0 | 32.3% | 34.8% | 81.9% | 58.6% |
| H · Gradients | 100.0 | 21.7 | 32.0 | 61.0 | 31.3% | 34.2% | 82.6% | 59.7% |
| I · Interventions | 100.0 | 22.0 | 29.3 | 59.7 | 30.0% | 33.3% | 82.7% | 58.9% |
| J · Interference | 100.0 | 22.0 | 38.7 | 89.3 | 35.5% | 37.2% | 80.9% | 58.1% |
| K · Graph + feedback | 100.0 | 15.7 | 31.7 | 64.0 | 23.8% | 28.3% | 82.4% | 58.9% |
| L · Random + feedback | 100.0 | 16.3 | 23.3 | 46.0 | 24.5% | 28.3% | 83.5% | 58.5% |

| Unedited | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | 0.0 | 0.0 | 0.0 | 0.0 | 0.0% | 10.5% | 86.2% | 63.6% |

| Paired difference | Strict [95%] | Harmful [95%] | Lost [95%] |
| --- | ---: | ---: | ---: |
| K minus L | -0.7 [-6.0, +4.3] | +8.3 [+1.3, +15.3] | +18.0 [-0.3, +36.0] |
| K minus A | -7.0 [-13.3, -1.3] | -1.7 [-8.7, +5.7] | -6.0 [-24.0, +11.0] |
| K minus B | -9.0 [-16.0, -2.3] | +2.3 [-6.0, +10.3] | +4.7 [-16.7, +24.7] |
| K minus C | -9.3 [-17.3, -1.7] | +1.7 [-8.0, +11.3] | +13.0 [-6.0, +33.0] |
| K minus D | -9.3 [-17.3, -1.7] | -4.0 [-13.3, +5.3] | -19.7 [-41.7, +2.3] |

### All proposals applied independently

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M4 full trace | 200.0 | 35.0 | 50.0 | 98.0 | 51.0% | 46.0% | 80.5% | 55.8% |
| B · M4 activations | 200.0 | 41.0 | 47.3 | 89.7 | 54.5% | 47.5% | 81.0% | 56.7% |
| C · Fixed layer 0 | 200.0 | 35.0 | 37.0 | 62.0 | 44.5% | 40.5% | 83.1% | 58.6% |
| D · Numeric graph | 200.0 | 39.7 | 71.3 | 153.3 | 63.3% | 55.5% | 76.9% | 50.9% |
| E · Structure | 200.0 | 38.3 | 53.3 | 103.3 | 55.8% | 48.8% | 80.1% | 55.1% |
| F · Weights | 200.0 | 38.0 | 55.3 | 110.0 | 55.2% | 50.2% | 79.7% | 54.8% |
| G · Activations | 200.0 | 34.3 | 56.3 | 114.3 | 56.3% | 50.0% | 79.5% | 54.6% |
| H · Gradients | 200.0 | 38.7 | 52.7 | 95.3 | 55.0% | 49.8% | 80.6% | 56.1% |
| I · Interventions | 200.0 | 38.0 | 52.0 | 97.3 | 54.8% | 48.8% | 80.5% | 55.9% |
| J · Interference | 200.0 | 38.7 | 60.7 | 129.0 | 59.0% | 52.0% | 78.5% | 53.7% |
| K · Graph + feedback | 200.0 | 33.0 | 54.7 | 104.7 | 48.8% | 42.8% | 80.3% | 55.7% |
| L · Random + feedback | 200.0 | 33.3 | 46.0 | 89.0 | 50.2% | 44.0% | 81.2% | 56.0% |

### Selection and construction exchanged

| Select | Apply | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: | ---: |
| K | K | 15.7 | 31.7 | 64.0 |
| K | L | 16.3 | 23.7 | 47.0 |
| L | K | 16.3 | 28.7 | 55.7 |
| L | L | 16.3 | 23.3 | 46.0 |
| C | K | 21.0 | 41.0 | 81.7 |
| C | L | 20.0 | 35.0 | 67.7 |
| A | K | 21.0 | 33.0 | 65.7 |
| A | L | 20.0 | 26.0 | 49.3 |

### Results by seed

| Seed | Edits | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: | ---: |
| A2101 | 100 | 21 | 36 | 84 |
| A2107 | 100 | 22 | 37 | 79 |
| A2111 | 100 | 25 | 27 | 47 |
| B2101 | 100 | 26 | 26 | 49 |
| B2107 | 100 | 25 | 36 | 73 |
| B2111 | 100 | 23 | 26 | 56 |
| C2101 | 100 | 25 | 30 | 51 |
| D2101 | 100 | 28 | 34 | 85 |
| D2107 | 100 | 27 | 36 | 79 |
| D2111 | 100 | 20 | 37 | 87 |
| E2101 | 100 | 19 | 32 | 72 |
| E2107 | 100 | 28 | 30 | 61 |
| E2111 | 100 | 24 | 24 | 56 |
| F2101 | 100 | 20 | 30 | 65 |
| F2107 | 100 | 30 | 31 | 55 |
| F2111 | 100 | 16 | 45 | 100 |
| G2101 | 100 | 15 | 33 | 65 |
| G2107 | 100 | 26 | 35 | 92 |
| G2111 | 100 | 20 | 30 | 65 |
| H2101 | 100 | 17 | 34 | 65 |
| H2107 | 100 | 25 | 35 | 65 |
| H2111 | 100 | 23 | 27 | 53 |
| I2101 | 100 | 19 | 27 | 52 |
| I2107 | 100 | 25 | 23 | 44 |
| I2111 | 100 | 22 | 38 | 83 |
| J2101 | 100 | 19 | 34 | 80 |
| J2107 | 100 | 25 | 38 | 82 |
| J2111 | 100 | 22 | 44 | 106 |
| K2101 | 100 | 16 | 29 | 60 |
| K2107 | 100 | 18 | 35 | 78 |
| K2111 | 100 | 13 | 31 | 54 |
| L2101 | 100 | 8 | 19 | 30 |
| L2107 | 100 | 18 | 32 | 70 |
| L2111 | 100 | 23 | 19 | 38 |

![Phase 53 · Twelve versions on unseen CounterFact requests · 1](figures/53-1.png)

Source: master notebook, cells 234–235 (one-based). [Date provenance](README.md#dates).
