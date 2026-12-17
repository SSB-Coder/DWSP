[All phases](README.md) · Milestone 4 · Phase 43

# Ten versions on fresh CounterFact requests

Each controller selects 100 of the same 200 fresh CounterFact requests. A strict success requires preference for the requested answer on the source, a newly successful hidden wording and no previously correct neighbor lost out of eight. Harm counts edits that lost at least one. Lost counts the neighboring answers. Source, rephrase, neighbor and CounterFact+ percentages cover all 200 requests, retaining the baseline when skipped. CounterFact+ uses eight prefixed neighbors.

One request switched to a positive source margin between screening and batched scoring. We kept the preselected panel and used the measured pre-edit scores. The primary comparison is I minus J. We resample subjects 5,000 times after averaging seeds. Secondary comparisons are exploratory. Validation uses 80 requests and 20 already-correct reversed requests. The calibrated I threshold still edited a mean of 16 of those 20 controls. The observed harm frontier uses test outcomes retrospectively. It cannot serve as a deployable threshold. Exchanging selection and construction reuses measured proposals from the same seed.

*Historical record. Labels and evaluation panels can change between milestones.*

### Top 100 per version

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Previous d1 | 100.0 | 10.0 | 15.0 | 19.0 | 12.7% | 21.3% | 87.0% | 61.4% |
| B · Previous random | 100.0 | 11.0 | 27.7 | 53.3 | 21.5% | 25.3% | 84.9% | 59.6% |
| C · Fixed layer 0 | 100.0 | 17.0 | 26.0 | 31.0 | 28.0% | 23.0% | 86.4% | 64.2% |
| D · Numerical + trace | 100.0 | 15.0 | 42.0 | 79.7 | 33.2% | 33.8% | 83.2% | 56.0% |
| E · Activations | 100.0 | 15.7 | 24.7 | 32.7 | 24.3% | 27.7% | 86.2% | 61.3% |
| F · Add logits | 100.0 | 14.0 | 25.0 | 36.7 | 24.3% | 25.3% | 85.9% | 61.2% |
| G · Full trace | 100.0 | 13.7 | 41.7 | 76.3 | 31.8% | 31.7% | 83.4% | 59.5% |
| H · Interventions | 100.0 | 14.0 | 40.0 | 71.3 | 31.5% | 32.2% | 83.7% | 61.3% |
| I · d1 + feedback | 100.0 | 13.0 | 30.3 | 47.3 | 27.2% | 27.2% | 85.2% | 61.3% |
| J · Random + feedback | 100.0 | 9.7 | 34.7 | 60.3 | 22.3% | 26.8% | 84.4% | 59.6% |

| Unedited | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | 0.0 | 0.0 | 0.0 | 0.0 | 0.5% | 11.0% | 88.1% | 64.4% |

| Paired difference | Strict [95%] | Harmful [95%] | Lost [95%] |
| --- | ---: | ---: | ---: |
| I minus J | +3.3 [-1.3, +8.0] | -4.3 [-12.3, +3.0] | -13.0 [-30.3, +2.7] |
| I minus A | +3.0 [-2.0, +8.3] | +15.3 [+7.0, +24.3] | +28.3 [+14.0, +44.0] |
| I minus C | -4.0 [-11.3, +3.3] | +4.3 [-4.0, +12.7] | +16.3 [+3.7, +29.7] |
| I minus G | -0.7 [-5.3, +3.7] | -11.3 [-16.7, -6.0] | -29.0 [-43.3, -16.3] |
| I minus H | -1.0 [-5.7, +3.7] | -9.7 [-15.0, -4.7] | -24.0 [-34.3, -14.0] |

### All proposals applied independently

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Previous d1 | 200.0 | 18.3 | 35.0 | 45.0 | 32.2% | 30.5% | 85.6% | 60.5% |
| B · Previous random | 200.0 | 22.3 | 54.7 | 93.3 | 41.2% | 38.0% | 82.5% | 55.7% |
| C · Fixed layer 0 | 200.0 | 19.0 | 42.0 | 49.0 | 35.0% | 29.5% | 85.4% | 60.3% |
| D · Numerical + trace | 200.0 | 24.3 | 74.3 | 147.7 | 54.5% | 48.7% | 79.0% | 50.6% |
| E · Activations | 200.0 | 24.7 | 42.3 | 55.7 | 40.2% | 37.3% | 84.8% | 58.6% |
| F · Add logits | 200.0 | 23.0 | 46.7 | 64.7 | 41.0% | 37.2% | 84.2% | 58.3% |
| G · Full trace | 200.0 | 21.7 | 65.3 | 107.3 | 49.5% | 42.7% | 81.6% | 55.4% |
| H · Interventions | 200.0 | 19.3 | 63.3 | 100.7 | 48.2% | 42.8% | 81.9% | 57.5% |
| I · d1 + feedback | 200.0 | 19.3 | 49.0 | 72.3 | 41.2% | 36.2% | 83.8% | 58.4% |
| J · Random + feedback | 200.0 | 17.7 | 60.0 | 96.7 | 41.3% | 36.7% | 82.2% | 56.4% |

### Validation cutoffs

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Previous d1 | 119.0 | 10.3 | 22.0 | 28.7 | 19.3% | 23.2% | 86.5% | 61.4% |
| B · Previous random | 34.7 | 2.3 | 7.3 | 13.7 | 6.2% | 14.5% | 87.3% | 63.6% |
| C · Fixed layer 0 | 168.0 | 18.0 | 36.0 | 42.0 | 33.5% | 28.0% | 85.8% | 61.5% |
| D · Numerical + trace | 22.0 | 3.7 | 8.3 | 15.0 | 7.8% | 16.5% | 87.2% | 63.2% |
| E · Activations | 160.7 | 22.0 | 35.0 | 45.7 | 34.0% | 34.3% | 85.4% | 59.8% |
| F · Add logits | 168.0 | 21.3 | 37.0 | 52.3 | 34.3% | 33.5% | 85.0% | 59.3% |
| G · Full trace | 35.0 | 4.7 | 20.7 | 44.3 | 15.2% | 20.2% | 85.3% | 63.1% |
| H · Interventions | 57.7 | 6.7 | 16.0 | 26.3 | 15.2% | 20.2% | 86.5% | 62.8% |
| I · d1 + feedback | 108.0 | 13.3 | 30.3 | 45.3 | 27.0% | 27.2% | 85.4% | 61.4% |
| J · Random + feedback | 52.7 | 4.7 | 14.3 | 23.0 | 9.2% | 17.3% | 86.7% | 62.2% |

| Validation | Already correct edited /20 | All requests edited /100 |
| --- | ---: | ---: |
| A · Previous d1 | 5.7 | 53.0 |
| B · Previous random | 1.0 | 18.0 |
| C · Fixed layer 0 | 20.0 | 88.0 |
| D · Numerical + trace | 4.7 | 16.0 |
| E · Activations | 12.7 | 79.3 |
| F · Add logits | 11.3 | 77.7 |
| G · Full trace | 12.3 | 26.3 |
| H · Interventions | 8.0 | 31.3 |
| I · d1 + feedback | 16.0 | 62.0 |
| J · Random + feedback | 5.0 | 27.7 |

| Observed ≤10 harmful | Edits | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: | ---: |
| A · Previous d1 | 72.3 | 6.3 | 10.0 | 12.7 |
| B · Previous random | 32.7 | 3.0 | 10.0 | 18.7 |
| C · Fixed layer 0 | 45.0 | 8.0 | 10.0 | 12.0 |
| D · Numerical + trace | 28.0 | 6.0 | 10.0 | 18.7 |
| E · Activations | 28.7 | 7.0 | 10.0 | 14.0 |
| F · Add logits | 24.3 | 4.3 | 10.0 | 14.3 |
| G · Full trace | 15.3 | 1.0 | 10.0 | 22.3 |
| H · Interventions | 21.7 | 3.3 | 10.0 | 17.7 |
| I · d1 + feedback | 20.0 | 2.7 | 10.0 | 15.3 |
| J · Random + feedback | 18.0 | 2.7 | 10.0 | 16.3 |

### Selection and construction exchanged

| Select | Apply | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: | ---: |
| I | I | 13.0 | 30.3 | 47.3 |
| I | J | 12.0 | 32.0 | 48.3 |
| J | I | 10.7 | 27.3 | 41.0 |
| J | J | 9.7 | 34.7 | 60.3 |
| C | I | 14.3 | 33.7 | 51.0 |
| C | J | 13.7 | 38.7 | 58.7 |
| A | I | 11.3 | 21.7 | 32.3 |
| A | J | 11.3 | 24.0 | 43.3 |

### Results by seed

| Seed | Edits | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: | ---: |
| A2101 | 100 | 11 | 9 | 10 |
| A2107 | 100 | 10 | 21 | 30 |
| A2111 | 100 | 9 | 15 | 17 |
| B2101 | 100 | 6 | 18 | 26 |
| B2107 | 100 | 11 | 29 | 53 |
| B2111 | 100 | 16 | 36 | 81 |
| C2101 | 100 | 17 | 26 | 31 |
| D2101 | 100 | 15 | 45 | 92 |
| D2107 | 100 | 17 | 42 | 68 |
| D2111 | 100 | 13 | 39 | 79 |
| E2101 | 100 | 17 | 22 | 31 |
| E2107 | 100 | 18 | 29 | 41 |
| E2111 | 100 | 12 | 23 | 26 |
| F2101 | 100 | 16 | 23 | 34 |
| F2107 | 100 | 15 | 27 | 38 |
| F2111 | 100 | 11 | 25 | 38 |
| G2101 | 100 | 12 | 48 | 100 |
| G2107 | 100 | 14 | 43 | 70 |
| G2111 | 100 | 15 | 34 | 59 |
| H2101 | 100 | 11 | 40 | 70 |
| H2107 | 100 | 15 | 51 | 99 |
| H2111 | 100 | 16 | 29 | 45 |
| I2101 | 100 | 12 | 36 | 62 |
| I2107 | 100 | 15 | 31 | 46 |
| I2111 | 100 | 12 | 24 | 34 |
| J2101 | 100 | 9 | 30 | 51 |
| J2107 | 100 | 9 | 37 | 63 |
| J2111 | 100 | 11 | 37 | 67 |

![Phase 43 · Ten versions on fresh CounterFact requests · 1](figures/43-1.png)

Source: master notebook, cells 206–207 (one-based). [Date provenance](README.md#dates).
