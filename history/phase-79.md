[All phases](README.md) · Milestone 8 · Phase 79

# Seven controllers at equal coverage

For each run we selected the highest-ranked 200 of 400 CounterFact and 100 of 200 zsRE requests. Subjects were screened for source failure. Three training seeds were paired across controllers. A, C and D differ only in request ranking. Their identical edits were measured once per seed and checked again in the independent replay. The evaluation therefore covers 12,600 policy outcomes from 9,000 distinct policy-by-case executions, before any replay.

For CounterFact we compare mean answer log probabilities. Harm is the loss of one or more previously correct neighbor preferences. Lost counts the individual preferences. CF+ records eight additional contextual prompts. On zsRE, source and rephrase must both be fully correct under teacher forcing, with a newly complete rephrase and no lost locality tokens. The first token is measured on the rephrase. Skipped cases retain baseline scores.

Only F versus G on strict CounterFact success was the primary comparison. The 95% intervals use 5,000 paired subject resamples after averaging over seeds, conditional on the fitted policies and locked selection decisions. They do not capture all training variation. Other contrasts are exploratory and unadjusted for multiplicity.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | CF strict / 100 | CF harmful / 100 | CF lost / 100 | zsRE strict / 100 | zsRE harmful / 100 | zsRE lost / 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M7 G rebuilt | 16.5 | 23.5 | 45.7 | 0.0 | 2.3 | 2.3 |
| B · M7 H rebuilt | 23.3 | 20.0 | 35.2 | 0.0 | 1.0 | 1.0 |
| C · Success calibration | 17.2 | 20.8 | 38.8 | 0.0 | 2.7 | 2.7 |
| D · Harm and loss calibration | 16.5 | 23.0 | 44.7 | 0.0 | 2.0 | 2.0 |
| E · Paired strengths + joint calibration | 16.3 | 17.5 | 31.0 | 0.0 | 1.3 | 1.3 |
| F · E + generated-answer training | 15.8 | 20.3 | 35.5 | 0.0 | 1.7 | 1.7 |
| G · F with random-initialized trained head | 16.0 | 19.5 | 35.5 | 0.0 | 0.0 | 0.0 |

**CounterFact across all 400 subjects, including skips**

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 0.0 | 0.0 | 0.0 | 0.0 | 0.0% | 12.8% | 87.9% | 66.2% |
| A | 200.0 | 33.0 | 47.0 | 91.3 | 27.0% | 28.2% | 85.0% | 60.9% |
| B | 200.0 | 46.7 | 40.0 | 70.3 | 30.5% | 31.0% | 85.8% | 61.9% |
| C | 200.0 | 34.3 | 41.7 | 77.7 | 26.0% | 27.7% | 85.5% | 60.9% |
| D | 200.0 | 33.0 | 46.0 | 89.3 | 26.7% | 28.2% | 85.1% | 60.8% |
| E | 200.0 | 32.7 | 35.0 | 62.0 | 24.1% | 26.0% | 86.0% | 61.1% |
| F | 200.0 | 31.7 | 40.7 | 71.0 | 24.5% | 26.0% | 85.7% | 60.5% |
| G | 200.0 | 32.0 | 39.0 | 71.0 | 23.3% | 26.7% | 85.7% | 61.5% |

**zsRE across all 200 subjects, including skips**

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Locality | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 0.0 | 0.0 | 0.0 | 0.0 | 25.6% | 24.6% | 32.8% | 0.0% |
| A | 100.0 | 0.0 | 2.3 | 2.3 | 29.9% | 28.2% | 32.8% | 0.0% |
| B | 100.0 | 0.0 | 1.0 | 1.0 | 28.5% | 27.8% | 32.9% | 0.0% |
| C | 100.0 | 0.0 | 2.7 | 2.7 | 29.8% | 28.0% | 32.8% | 0.0% |
| D | 100.0 | 0.0 | 2.0 | 2.0 | 30.0% | 28.4% | 32.8% | 0.0% |
| E | 100.0 | 0.0 | 1.3 | 1.3 | 29.8% | 28.4% | 32.8% | 0.0% |
| F | 100.0 | 0.0 | 1.7 | 1.7 | 30.1% | 29.0% | 32.8% | 0.0% |
| G | 100.0 | 0.0 | 0.0 | 0.0 | 27.8% | 26.7% | 32.9% | 0.0% |

**Per-seed CounterFact counts out of 200 edits**

| Version | Seed | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: | ---: |
| A | 2101 | 32 | 50 | 86 |
| A | 2107 | 33 | 42 | 70 |
| A | 2111 | 34 | 49 | 118 |
| B | 2101 | 47 | 50 | 102 |
| B | 2107 | 48 | 31 | 44 |
| B | 2111 | 45 | 39 | 65 |
| C | 2101 | 33 | 46 | 79 |
| C | 2107 | 36 | 31 | 41 |
| C | 2111 | 34 | 48 | 113 |
| D | 2101 | 32 | 46 | 79 |
| D | 2107 | 33 | 42 | 70 |
| D | 2111 | 34 | 50 | 119 |
| E | 2101 | 37 | 37 | 60 |
| E | 2107 | 28 | 28 | 36 |
| E | 2111 | 33 | 40 | 90 |
| F | 2101 | 29 | 44 | 72 |
| F | 2107 | 35 | 35 | 44 |
| F | 2111 | 31 | 43 | 97 |
| G | 2101 | 40 | 49 | 102 |
| G | 2107 | 29 | 28 | 43 |
| G | 2111 | 27 | 40 | 68 |

**Paired differences per 100 selected, with 95% intervals**

| Comparison | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: |
| F minus G | -0.2 [-4.3, +3.8] | +0.8 [-3.7, +5.2] | 0.0 [-9.8, +9.5] |
| F minus E | -0.5 [-2.5, +1.5] | +2.8 [+0.8, +4.8] | +4.5 [+0.3, +8.8] |
| F minus A | -0.7 [-3.3, +2.0] | -3.2 [-6.3, -0.2] | -10.2 [-17.8, -3.5] |
| E minus A | -0.2 [-2.5, +2.2] | -6.0 [-8.8, -3.2] | -14.7 [-22.3, -7.8] |
| C minus A | +0.7 [-0.7, +2.2] | -2.7 [-4.3, -1.0] | -6.8 [-11.5, -2.8] |
| D minus A | 0.0 [-0.5, +0.5] | -0.5 [-1.3, +0.2] | -1.0 [-2.7, +0.2] |
| A minus B | -6.8 [-11.2, -2.5] | +3.5 [-0.8, +7.8] | +10.5 [+0.7, +20.5] |

![Phase 79 · Seven controllers at equal coverage · 1](figures/79-1.png)

Source: master notebook, cells 315–316 (one-based). [Date provenance](README.md#dates).
