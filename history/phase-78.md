[All phases](README.md) · Milestone 8 · Phase 78

# When did the controllers choose to skip?

For each run we chose the score cutoff using the remaining 40 validation requests and 20 clean reversals. Each strict success earned 2 points. A harmful edit cost 1.35 points, a lost neighbor cost 0.255 and any edit cost 0.06. Ties favored fewer edits. The same cutoff was then applied to CounterFact and zsRE without test tuning.

The clean column shows how often the model edited validation reversals where the requested answer was already preferred. It is a diagnostic on cutoff selection. Compare models at the same number of edits in Phase 79.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | Cutoffs in seed order | Clean edits / 20 | CF edits | Skipped | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.802 / 1.495 / 1.337 | 6.3 | 126.0 | 274.0 | 21.3 | 31.0 | 59.3 |
| B | 1.467 / 1.125 / 1.186 | 7.7 | 103.0 | 297.0 | 27.0 | 21.7 | 39.3 |
| C | 0.167 / 0.306 / 0.399 | 7.3 | 151.3 | 248.7 | 26.0 | 34.3 | 65.7 |
| D | 0.365 / 1.208 / 1.681 | 4.3 | 89.7 | 310.3 | 15.0 | 21.0 | 36.0 |
| E | -0.638 / 0.157 / -0.140 | 10.7 | 221.7 | 178.3 | 37.3 | 44.7 | 82.3 |
| F | -0.267 / 0.110 / -0.024 | 10.3 | 222.0 | 178.0 | 36.0 | 50.0 | 93.0 |
| G | -0.067 / 0.183 / 0.728 | 5.3 | 60.0 | 340.0 | 12.0 | 14.0 | 27.0 |

**zsRE at the same cutoffs, out of 200**

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Locality | Hidden first token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M7 G rebuilt | 100.3 | 0.0 | 3.0 | 3.0 | 29.8% | 28.7% | 32.7% | 0.0% |
| B · M7 H rebuilt | 26.0 | 0.0 | 0.3 | 0.3 | 26.4% | 25.6% | 32.8% | 0.0% |
| C · Success calibration | 103.3 | 0.0 | 3.0 | 3.0 | 29.8% | 28.7% | 32.7% | 0.0% |
| D · Harm and loss calibration | 66.3 | 0.0 | 2.3 | 2.3 | 28.5% | 27.6% | 32.6% | 0.0% |
| E · Paired strengths + joint calibration | 131.0 | 0.0 | 3.0 | 4.0 | 30.9% | 29.6% | 32.8% | 0.0% |
| F · E + generated-answer training | 138.3 | 0.0 | 3.7 | 5.0 | 31.2% | 30.3% | 32.8% | 0.0% |
| G · F with random-initialized trained head | 33.0 | 0.0 | 0.0 | 0.0 | 26.2% | 25.1% | 32.8% | 0.0% |

![Phase 78 · When did the controllers choose to skip? · 1](figures/78-1.png)

Source: master notebook, cells 313–314 (one-based). [Date provenance](README.md#dates).
