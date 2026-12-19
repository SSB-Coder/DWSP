[All phases](README.md) · Milestone 7 · Phase 71

# When would the controllers abstain?

With a freely chosen number of edits, G acted on 110.0 of 400 requests and caused harm on 31.3. These totals depend on coverage. Phase 72 fixes the number of edits for a fair comparison.

For each run, 80 validation requests and 20 clean reversals determined a cutoff. The objective added 2 per strict success and subtracted 1.35 per harmful edit, 0.255 per lost neighbor and 0.06 per edit. Ties favored fewer edits. The same cutoff was then applied to zsRE without tuning.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | Cutoffs in seed order | Edits | Skipped | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.099 / 0.140 / 0.008 | 130.3 | 269.7 | 37.3 | 39.7 | 74.7 |
| B | 1.534 / 0.038 / 0.004 | 179.7 | 220.3 | 39.0 | 44.7 | 69.3 |
| C | -8.188 | 348.0 | 52.0 | 75.0 | 77.0 | 125.0 |
| D | 1.283 / 1.549 / 0.187 | 98.7 | 301.3 | 20.7 | 30.3 | 61.7 |
| E | 1.186 / 1.310 / 1.187 | 42.0 | 358.0 | 11.3 | 14.0 | 26.3 |
| F | 0.943 / 1.671 / 0.445 | 146.0 | 254.0 | 31.7 | 44.3 | 88.7 |
| G | 0.926 / 1.370 / 1.409 | 110.0 | 290.0 | 27.3 | 31.3 | 60.0 |
| H | 0.903 / 1.390 / 1.842 | 88.0 | 312.0 | 24.7 | 24.0 | 46.0 |

**zsRE with the same cutoffs, out of 200**

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Locality | Hidden first token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Rebuilt M6 M | 107.3 | 0.0 | 1.7 | 1.7 | 32.0% | 29.7% | 34.6% | 0.0% |
| B · Rebuilt M6 N | 10.7 | 0.0 | 0.0 | 0.0 | 28.1% | 27.0% | 34.5% | 0.0% |
| C · Fixed layer zero | 196.0 | 0.0 | 8.0 | 8.0 | 35.2% | 31.4% | 34.3% | 0.0% |
| D · Complete sparse action | 69.0 | 0.0 | 1.3 | 1.3 | 30.4% | 28.2% | 34.5% | 0.0% |
| E · Complete + contrastive | 47.7 | 0.0 | 1.7 | 1.7 | 30.0% | 27.9% | 34.5% | 0.0% |
| F · Complete + revision | 100.3 | 0.0 | 2.7 | 2.7 | 31.5% | 29.1% | 34.7% | 0.0% |
| G · Contrastive + revision | 93.3 | 0.0 | 2.3 | 2.3 | 31.9% | 29.2% | 34.6% | 0.0% |
| H · Matched random G | 54.0 | 0.3 | 1.7 | 1.7 | 29.7% | 28.0% | 34.5% | 0.2% |

![Phase 71 · When would the controllers abstain? · 1](figures/71-1.png)

Source: master notebook, cells 291–292 (one-based). [Date provenance](README.md#dates).
