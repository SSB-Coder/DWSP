[All phases](README.md) · Milestone 8 · Phase 76

# Did recalibration fix overconfidence?

The first 40 validation subjects fitted a separate regularized logistic correction for each applicable policy and seed. C recalibrates strict success. D recalibrates harm and the expected fraction of neighbors lost. E, F and G recalibrate all three. Corrections adjust rankings after proposal generation. They cannot repair an individual weight change. A, C and D therefore have identical outcomes when every edit is forced.

The first table compares predicted and observed frequencies on all 400 CounterFact proposals per seed. AUROC measures ranking, with 0.5 indicating chance. A smaller Brier score indicates less squared probability error. A monotone calibration can reduce error while leaving AUROC unchanged.

Uncertainty here is a proxy based on predicted Bernoulli variance. It is twice the sum of the strict and harm variances. E, F and G subtract 0.12 times this value from their score. Each quartile contains 100 cases per seed. An overconfident model can still assign a low uncertainty score to a poor edit.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | Strict AUC | Harm AUC | Strict Brier | Harm Brier | Strict forecast | Strict actual | Harm forecast | Harm actual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.483 | 0.587 | 0.335 | 0.193 | 55.2% | 17.0% | 6.4% | 21.8% |
| B | 0.598 | 0.581 | 0.279 | 0.152 | 46.7% | 19.4% | 5.1% | 16.6% |
| C | 0.483 | 0.587 | 0.152 | 0.193 | 20.3% | 17.0% | 6.4% | 21.8% |
| D | 0.483 | 0.587 | 0.335 | 0.170 | 55.2% | 17.0% | 25.0% | 21.8% |
| E | 0.487 | 0.570 | 0.156 | 0.160 | 19.1% | 17.2% | 23.9% | 19.2% |
| F | 0.478 | 0.569 | 0.158 | 0.166 | 18.5% | 17.6% | 23.7% | 20.6% |
| G | 0.643 | 0.579 | 0.129 | 0.165 | 16.5% | 15.4% | 28.8% | 19.7% |

**Average uncertainty and outcomes by uncertainty quartile**

| Version | Mean uncertainty | Strict low | Harm low | Strict high | Harm high |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 51.6% | 22.3% | 19.0% | 16.7% | 27.7% |
| B | 43.3% | 13.7% | 13.7% | 25.0% | 19.0% |
| C | 41.7% | 19.0% | 14.0% | 16.3% | 27.3% |
| D | 76.9% | 21.3% | 17.7% | 17.0% | 28.0% |
| E | 62.6% | 15.0% | 14.0% | 16.7% | 23.0% |
| F | 62.4% | 17.0% | 14.0% | 17.7% | 28.3% |
| G | 64.3% | 9.3% | 12.3% | 21.3% | 25.3% |

**Logistic intercept and slope, by seed**

| Version | Seed | Strict | Harm | Lost fraction |
| --- | ---: | ---: | ---: | ---: |
| C | 2101 | -1.409 / 0.798 | Unchanged | Unchanged |
| C | 2107 | -1.692 / 0.347 | Unchanged | Unchanged |
| C | 2111 | -1.701 / 0.603 | Unchanged | Unchanged |
| D | 2101 | Unchanged | 0.175 / 0.308 | 0.131 / 0.766 |
| D | 2107 | Unchanged | -0.464 / 0.232 | -0.093 / 0.783 |
| D | 2111 | Unchanged | -0.089 / 0.459 | 0.081 / 0.755 |
| E | 2101 | -1.360 / 0.718 | 0.350 / 0.317 | 0.133 / 0.789 |
| E | 2107 | -1.356 / 0.873 | -0.008 / 0.608 | -0.049 / 0.933 |
| E | 2111 | -1.960 / 0.673 | 0.683 / 0.821 | 0.262 / 0.886 |
| F | 2101 | -1.093 / 0.633 | 0.102 / 0.337 | -0.057 / 0.779 |
| F | 2107 | -1.632 / 0.720 | -0.367 / 0.408 | -0.059 / 0.896 |
| F | 2111 | -1.822 / 0.613 | 0.187 / 0.721 | 0.109 / 0.847 |
| G | 2101 | -1.254 / 0.152 | -0.116 / 0.165 | 0.015 / 0.675 |
| G | 2107 | -1.261 / 0.741 | 0.945 / 0.690 | -0.016 / 0.842 |
| G | 2111 | -2.130 / 0.780 | -0.002 / 0.406 | -0.066 / 0.828 |

![Phase 76 · Did recalibration fix overconfidence? · 1](figures/76-1.png)

Source: master notebook, cells 309–310 (one-based). [Date provenance](README.md#dates).
