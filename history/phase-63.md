[All phases](README.md) · Milestone 6 · Phase 63

# Did feedback help on fresh requests?

On the matched 50-subject panel, d1 went from 10.3 to 12.0 strict successes and from 14.3 to 9.0 harmful edits after feedback. The paired success interval still includes zero. Free selection was sensitive to the training seed, ranging from 29 to 118 accepted edits for M and 0 to 374 for N out of 400.

M and N each received 256 feedback trials on training subjects per seed. Reward accounts for strict success, harm, individual neighbor losses, edit frequency and the number of changed entries. The paired graph compares forced actions on 50 unseen subjects before and after feedback. The separate free-decision table uses a cutoff chosen on 80 validation subjects and 20 already-correct reversals. Low coverage can hide weak editing performance.

*Historical record. Labels and evaluation panels can change between milestones.*

| Head | Seed | Trials | Strict | Harmful | Reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| M | 2101 | 256 | 30 | 76 | -0.435 |
| M | 2107 | 256 | 37 | 81 | -0.436 |
| M | 2111 | 256 | 38 | 74 | -0.334 |
| N | 2101 | 256 | 49 | 71 | -0.290 |
| N | 2107 | 256 | 35 | 86 | -0.504 |
| N | 2111 | 256 | 40 | 63 | -0.269 |

### Validation cutoff applied to all 400 requests

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M4 activations | 216.7 | 43.0 | 48.3 | 74.7 | 29.8% | 29.3% | 83.1% | 57.7% |
| B · M5 graph d1 | 10.0 | 1.7 | 4.3 | 8.3 | 1.7% | 13.4% | 85.0% | 62.1% |
| C · Fixed layer zero | 351.0 | 65.0 | 70.0 | 111.0 | 40.5% | 37.5% | 82.2% | 55.9% |
| D · M5 graph random | 1.0 | 0.7 | 0.0 | 0.0 | 0.2% | 12.4% | 85.2% | 62.4% |
| E · Expanded d1 | 7.0 | 2.0 | 4.0 | 6.3 | 1.7% | 13.6% | 85.1% | 62.2% |
| F · Expanded random | 1.0 | 0.7 | 0.3 | 0.3 | 0.2% | 12.5% | 85.2% | 62.4% |
| G · Full d1 head | 1.0 | 0.3 | 0.7 | 0.7 | 0.2% | 12.5% | 85.2% | 62.3% |
| H · Full random head | 2.7 | 1.7 | 1.0 | 1.3 | 0.7% | 12.8% | 85.2% | 62.1% |
| I · Dynamic graph | 111.3 | 22.0 | 23.3 | 39.0 | 15.1% | 21.4% | 84.1% | 59.8% |
| J · Outcome prediction | 4.3 | 1.3 | 2.3 | 3.3 | 1.0% | 13.1% | 85.1% | 62.3% |
| K · Sparse groups | 15.3 | 5.0 | 6.7 | 11.7 | 3.2% | 14.3% | 84.9% | 62.0% |
| L · Direct rank one | 31.0 | 3.0 | 18.7 | 65.0 | 5.9% | 15.6% | 83.2% | 61.2% |
| M · Combined d1 | 62.3 | 15.7 | 20.0 | 31.3 | 11.2% | 18.9% | 84.3% | 61.2% |
| N · Combined random | 150.0 | 30.3 | 23.0 | 40.3 | 17.7% | 24.0% | 84.0% | 59.5% |

### Sensitivity to training seed

| Run | Strict / 200 | Harmful | Lost | Free edits / 400 | Free strict | Free harmful |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M2101 | 50 | 44 | 76 | 118 | 34 | 31 |
| M2107 | 42 | 49 | 85 | 40 | 6 | 18 |
| M2111 | 46 | 52 | 104 | 29 | 7 | 11 |
| N2101 | 43 | 67 | 134 | 0 | 0 | 0 |
| N2107 | 43 | 44 | 72 | 76 | 18 | 20 |
| N2111 | 52 | 36 | 64 | 374 | 73 | 49 |

![Phase 63 · Did feedback help on fresh requests? · 1](figures/63-1.png)

Source: master notebook, cells 262–263 (one-based). [Date provenance](README.md#dates).
