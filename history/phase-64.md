[All phases](README.md) · Milestone 6 · Phase 64

# Fourteen versions at equal coverage

Per 100 selected CounterFact edits, the combined d1 system averaged 23.0 strict successes and 24.2 harmful edits. The matched random head averaged 23.0 and 24.5. The paired success difference was 0.0 [-4.8, +4.8] with a 95% interval. On these subjects the paired success difference for M compared with the older graph system B was +3.8 [-0.5, +8.2] per 100. The interval includes zero. Fixed layer zero lost fewer neighboring answers than M.

Strict success requires preference for the requested answer on the original prompt and a newly successful hidden paraphrase, without losing any previously correct answer on eight hidden neighboring facts. Harm means losing at least one. Lost counts individual losses. Source, rephrase, nearby and CounterFact+ rates cover all 400 subjects, retaining original scores on skipped requests. CounterFact+ adds eight prefixed neighbor prompts per request.

The primary comparison is M against N, using the same pretrained request encoder and matched adaptation. Intervals resample subjects after averaging seeds. No test-based parameter selection was allowed. Dashed lines show registered targets. The other 12 versions and alternative comparisons are exploratory.

*Historical record. Labels and evaluation panels can change between milestones.*

### Each policy selects 200 of the same 400 requests

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M4 activations | 200.0 | 41.7 | 45.0 | 69.3 | 28.4% | 28.8% | 83.2% | 57.5% |
| B · M5 graph d1 | 200.0 | 38.3 | 45.0 | 75.0 | 24.7% | 27.9% | 83.2% | 56.4% |
| C · Fixed layer zero | 200.0 | 45.0 | 41.0 | 61.0 | 28.5% | 28.2% | 83.7% | 59.4% |
| D · M5 graph random | 200.0 | 36.0 | 45.0 | 77.7 | 24.8% | 28.7% | 82.9% | 57.0% |
| E · Expanded d1 | 200.0 | 44.3 | 56.0 | 108.3 | 32.0% | 31.4% | 81.9% | 56.5% |
| F · Expanded random | 200.0 | 41.7 | 63.7 | 125.0 | 32.8% | 32.2% | 81.5% | 55.3% |
| G · Full d1 head | 200.0 | 41.0 | 64.3 | 127.3 | 31.7% | 32.5% | 81.4% | 56.1% |
| H · Full random head | 200.0 | 41.7 | 74.7 | 162.0 | 33.2% | 35.1% | 80.3% | 53.2% |
| I · Dynamic graph | 200.0 | 43.3 | 58.7 | 110.3 | 31.7% | 31.8% | 81.9% | 56.4% |
| J · Outcome prediction | 200.0 | 45.7 | 70.3 | 128.3 | 35.6% | 34.4% | 81.4% | 56.5% |
| K · Sparse groups | 200.0 | 38.3 | 69.3 | 118.7 | 33.5% | 31.4% | 81.6% | 56.6% |
| L · Direct rank one | 200.0 | 16.0 | 82.3 | 204.3 | 26.8% | 24.8% | 79.2% | 58.3% |
| M · Combined d1 | 200.0 | 46.0 | 48.3 | 88.3 | 31.8% | 31.2% | 82.5% | 57.6% |
| N · Combined random | 200.0 | 46.0 | 49.0 | 90.0 | 30.0% | 31.4% | 82.5% | 57.4% |

### Paired differences per 100 selected edits

| Pair | Strict, 95% | Harmful, 95% | Lost, 95% |
| --- | ---: | ---: | ---: |
| M − N | 0.0 [-4.8, +4.8] | -0.3 [-5.5, +5.0] | -0.8 [-12.8, +11.3] |
| M − A | +2.2 [-2.5, +6.8] | +1.7 [-2.8, +6.3] | +9.5 [+0.8, +18.8] |
| M − B | +3.8 [-0.5, +8.2] | +1.7 [-3.5, +6.8] | +6.7 [-2.8, +16.8] |
| M − C | +0.5 [-5.8, +6.7] | +3.7 [-3.2, +10.5] | +13.7 [+1.2, +26.2] |
| E − F | +1.3 [-3.0, +5.7] | -3.8 [-9.2, +1.5] | -8.3 [-21.7, +5.3] |
| G − H | -0.3 [-4.8, +4.5] | -5.2 [-11.8, +1.5] | -17.3 [-36.8, +1.8] |
| I − E | -0.5 [-2.8, +1.8] | +1.3 [-1.3, +4.2] | +1.0 [-5.5, +7.2] |
| J − E | +0.7 [-2.2, +3.5] | +7.2 [+4.0, +10.5] | +10.0 [+2.8, +17.7] |
| K − J | -3.7 [-7.3, 0.0] | -0.5 [-5.0, +4.0] | -4.8 [-16.2, +6.3] |
| L − J | -14.8 [-20.2, -10.0] | +6.0 [-0.3, +12.2] | +38.0 [+18.8, +58.3] |

### Every proposal scored separately

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M4 activations | 400.0 | 74.0 | 83.0 | 138.0 | 50.5% | 42.4% | 81.2% | 54.1% |
| B · M5 graph d1 | 400.0 | 71.3 | 102.0 | 173.0 | 50.2% | 42.1% | 80.3% | 52.4% |
| C · Fixed layer zero | 400.0 | 68.0 | 71.0 | 113.0 | 42.5% | 38.8% | 82.1% | 54.9% |
| D · M5 graph random | 400.0 | 66.7 | 95.3 | 180.3 | 49.0% | 42.4% | 80.0% | 52.7% |
| E · Expanded d1 | 400.0 | 83.3 | 100.3 | 183.7 | 56.6% | 47.3% | 79.7% | 52.2% |
| F · Expanded random | 400.0 | 72.7 | 118.0 | 241.0 | 58.3% | 48.0% | 78.0% | 50.2% |
| G · Full d1 head | 400.0 | 79.7 | 110.7 | 209.0 | 58.2% | 47.9% | 78.9% | 51.4% |
| H · Full random head | 400.0 | 73.3 | 124.3 | 259.0 | 57.4% | 49.8% | 77.4% | 48.6% |
| I · Dynamic graph | 400.0 | 81.0 | 104.7 | 193.3 | 57.5% | 48.0% | 79.4% | 51.7% |
| J · Outcome prediction | 400.0 | 80.7 | 116.0 | 212.3 | 60.0% | 49.2% | 78.8% | 51.1% |
| K · Sparse groups | 400.0 | 74.7 | 111.3 | 198.3 | 57.4% | 46.1% | 79.3% | 50.8% |
| L · Direct rank one | 400.0 | 25.0 | 114.0 | 254.0 | 35.9% | 27.3% | 79.9% | 62.9% |
| M · Combined d1 | 400.0 | 79.3 | 79.0 | 141.0 | 51.7% | 43.3% | 81.0% | 53.6% |
| N · Combined random | 400.0 | 69.3 | 74.7 | 136.3 | 47.0% | 41.2% | 81.1% | 53.9% |

### Unmodified Qwen

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | 0.0 | 0.0 | 0.0 | 0.0 | 0.0% | 12.2% | 85.2% | 62.4% |

![Phase 64 · Fourteen versions at equal coverage · 1](figures/64-1.png)

Source: master notebook, cells 264–265 (one-based). [Date provenance](README.md#dates).
