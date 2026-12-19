[All phases](README.md) · Milestone 7 · Phase 72

# Eight versions at equal coverage

We selected the highest-ranked 200 of 400 CounterFact requests and 100 of 200 zsRE requests per run. Both panels screened for initial source failures. Each version used seeds 2101, 2107 and 2111 except deterministic C. These are study-specific benchmark subsets. The first table reports outcomes per 100 selected. Subsequent tables include skips at their original scores.

The CounterFact score compares mean log probabilities for two target strings. A strict CounterFact success requires both prompts to favor the new target, a newly corrected hidden rephrase and zero losses among eight nearby facts. Harm means at least one previously correct neighbor was lost. CF+ measures eight contextual variants separately. On zsRE, strict success requires all source and rephrase tokens correct under teacher forcing, a newly complete rephrase and no lost locality tokens. First token refers to the hidden rephrase.

The paired 95% intervals use 5,000 resamples of subjects after averaging across seeds. Each subject keeps its locked selection status under both policies. This covers subject variation conditional on these fitted policies. Only G versus H was primary. The exploratory comparisons have no adjustment for multiple testing.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | CF strict / 100 | CF harmful / 100 | CF lost / 100 | zsRE strict / 100 | zsRE harmful / 100 | zsRE lost / 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Rebuilt M6 M | 26.7 | 31.0 | 55.3 | 0.0 | 1.7 | 1.7 |
| B · Rebuilt M6 N | 22.8 | 29.0 | 51.0 | 0.0 | 2.0 | 2.0 |
| C · Fixed layer zero | 25.5 | 25.5 | 37.0 | 0.0 | 4.0 | 4.0 |
| D · Complete sparse action | 24.2 | 30.5 | 58.8 | 0.0 | 1.7 | 1.7 |
| E · Complete + contrastive | 22.8 | 28.3 | 56.5 | 0.0 | 1.7 | 1.7 |
| F · Complete + revision | 22.2 | 31.0 | 57.2 | 0.0 | 3.0 | 3.0 |
| G · Contrastive + revision | 23.3 | 26.0 | 48.7 | 0.0 | 3.3 | 3.3 |
| H · Matched random G | 25.7 | 24.0 | 44.0 | 0.3 | 4.0 | 4.0 |

**CounterFact across 400 subjects including unchanged skips**

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 0.0 | 0.0 | 0.0 | 0.0 | 0.0% | 10.2% | 86.0% | 63.7% |
| A | 200.0 | 53.3 | 62.0 | 110.7 | 34.5% | 33.1% | 82.8% | 58.6% |
| B | 200.0 | 45.7 | 58.0 | 102.0 | 29.4% | 31.2% | 82.9% | 59.3% |
| C | 200.0 | 51.0 | 51.0 | 74.0 | 33.0% | 29.5% | 84.0% | 61.7% |
| D | 200.0 | 48.3 | 61.0 | 117.7 | 30.3% | 32.0% | 82.4% | 58.4% |
| E | 200.0 | 45.7 | 56.7 | 113.0 | 29.6% | 30.6% | 82.6% | 58.8% |
| F | 200.0 | 44.3 | 62.0 | 114.3 | 30.1% | 31.7% | 82.6% | 58.8% |
| G | 200.0 | 46.7 | 52.0 | 97.3 | 28.8% | 30.7% | 83.1% | 58.7% |
| H | 200.0 | 51.3 | 48.0 | 88.0 | 29.8% | 30.2% | 83.3% | 59.7% |

**zsRE across 200 subjects including unchanged skips**

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Locality | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 0.0 | 0.0 | 0.0 | 0.0 | 27.8% | 26.5% | 34.5% | 0.0% |
| A | 100.0 | 0.0 | 1.7 | 1.7 | 31.8% | 29.5% | 34.6% | 0.0% |
| B | 100.0 | 0.0 | 2.0 | 2.0 | 31.6% | 29.4% | 34.8% | 0.0% |
| C | 100.0 | 0.0 | 4.0 | 4.0 | 31.3% | 28.7% | 34.4% | 0.0% |
| D | 100.0 | 0.0 | 1.7 | 1.7 | 31.6% | 29.1% | 34.6% | 0.0% |
| E | 100.0 | 0.0 | 1.7 | 1.7 | 32.0% | 29.2% | 34.5% | 0.0% |
| F | 100.0 | 0.0 | 3.0 | 3.0 | 31.7% | 29.3% | 34.6% | 0.0% |
| G | 100.0 | 0.0 | 3.3 | 3.3 | 32.1% | 29.2% | 34.6% | 0.0% |
| H | 100.0 | 0.3 | 4.0 | 4.0 | 31.3% | 29.3% | 34.5% | 0.2% |

**Per-seed CounterFact counts, 200 selected per run**

| Version | Seed | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: | ---: |
| A | 2101 | 48 | 57 | 91 |
| A | 2107 | 55 | 67 | 125 |
| A | 2111 | 57 | 62 | 116 |
| B | 2101 | 49 | 71 | 139 |
| B | 2107 | 33 | 67 | 107 |
| B | 2111 | 55 | 36 | 60 |
| C | 2101 | 51 | 51 | 74 |
| D | 2101 | 48 | 63 | 116 |
| D | 2107 | 52 | 54 | 97 |
| D | 2111 | 45 | 66 | 140 |
| E | 2101 | 41 | 61 | 114 |
| E | 2107 | 48 | 52 | 108 |
| E | 2111 | 48 | 57 | 117 |
| F | 2101 | 43 | 59 | 109 |
| F | 2107 | 42 | 63 | 98 |
| F | 2111 | 48 | 64 | 136 |
| G | 2101 | 44 | 54 | 97 |
| G | 2107 | 47 | 51 | 86 |
| G | 2111 | 49 | 51 | 109 |
| H | 2101 | 50 | 61 | 115 |
| H | 2107 | 56 | 36 | 53 |
| H | 2111 | 48 | 47 | 96 |

**Paired differences per 100 selected, with 95% intervals**

| Comparison | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: |
| G minus H | -2.3 [-6.7, +2.2] | +2.0 [-3.3, +7.2] | +4.7 [-7.5, +16.5] |
| G minus A | -3.3 [-7.3, +0.5] | -5.0 [-9.5, -0.5] | -6.7 [-17.5, +3.7] |
| G minus E | +0.5 [-1.8, +2.7] | -2.3 [-5.7, +1.0] | -7.8 [-16.7, +1.0] |
| F minus D | -2.0 [-4.5, +0.3] | +0.5 [-2.7, +3.7] | -1.7 [-7.0, +3.8] |
| A minus B | +3.8 [-0.8, +8.7] | +2.0 [-3.7, +7.7] | +4.3 [-10.2, +18.2] |

![Phase 72 · Eight versions at equal coverage · 1](figures/72-1.png)

Source: master notebook, cells 293–294 (one-based). [Date provenance](README.md#dates).
