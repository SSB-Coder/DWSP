[All phases](README.md) · Milestone 9 · Phase 83

# Independent evaluation

With 400 edits allowed per 800 requests, the pretrained-head policy F achieved 16.75 strict successes per 100 edits. The random-initialized, trained control G achieved 14.25. The paired difference was +2.50 points (95% interval -0.17 to +5.25). The interval includes zero. These data do not establish superiority or equivalence. Both policies used the pretrained d1-Omni encoder. F harmed at least one nearby preference in 20.67 per 100 edits, compared with 22.42 for G.

**Strict success** requires a newly positive hidden paraphrase margin, a positive post-edit source margin and zero previously positive neighbors lost among eight. Harm means one or more losses. CF+ measures the preference on those neighbors with the edited statement prepended. It is reported separately.

**Batch check.** Cases 10840 and 11429 failed the individual source screen but favored the requested answer in the 18-prompt baseline batch. Both already favored the hidden rephrase there. Neither could count as a strict success. We retained both under the locked protocol.

**Uncertainty.** We average the three paired seed outcomes for each subject, keep skips unchanged, then resample 800 subjects together for 20,000 draws. The 95% percentile interval conditions on these seeds and fixed selections. Only F minus G strict success is confirmatory. Forced scores measure every proposal. The free cutoff is a separate policy that may abstain.

*Historical record. Labels and evaluation panels can change between milestones.*

**Selected edits on CounterFact** · Mean counts across three seeds. Preference percentages include skipped requests.

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M7 G rebuilt | 400.0 | 79.0 | 89.3 | 169.0 | 26.0% | 27.0% | 85.9% | 58.7% |
| E · Paired strengths + joint calibration | 400.0 | 64.3 | 74.0 | 131.3 | 20.9% | 24.2% | 86.5% | 59.0% |
| F · E + generated-answer training | 400.0 | 67.0 | 82.7 | 150.3 | 22.0% | 24.8% | 86.2% | 58.3% |
| G · F with random-initialized trained head | 400.0 | 57.0 | 89.7 | 154.0 | 20.1% | 23.3% | 86.1% | 58.7% |

| Seed | F strict | G strict | F harmful | G harmful | Strict difference / 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2101 | 61 | 61 | 87 | 94 | +0.00 |
| 2107 | 55 | 51 | 91 | 77 | +1.00 |
| 2111 | 85 | 59 | 70 | 98 | +6.50 |

| Paired difference per 100 edits | Strict (95% CI) | Harmful | Lost preferences |
| --- | ---: | ---: | ---: |
| F minus G | +2.50 [-0.17, +5.25] | -1.75 [-5.08, +1.50] | -0.92 [-8.42, +6.83] |
| F minus E | +0.67 [-1.08, +2.42] | +2.17 [+0.25, +4.08] | +4.75 [+1.00, +8.67] |
| E minus A | -3.67 [-5.67, -1.67] | -3.83 [-6.08, -1.58] | -9.42 [-15.42, -3.83] |

**Unedited Qwen**

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.0 | 0.0 | 0.0 | 0.0 | 0.2% | 10.0% | 88.5% | 63.7% |

**Forced proposals**

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M7 G rebuilt | 800.0 | 148.0 | 161.0 | 289.3 | 47.1% | 41.4% | 84.1% | 53.7% |
| E · Paired strengths + joint calibration | 800.0 | 139.3 | 158.3 | 275.0 | 44.7% | 40.0% | 84.3% | 54.7% |
| F · E + generated-answer training | 800.0 | 140.7 | 170.7 | 305.0 | 45.3% | 40.3% | 83.8% | 53.7% |
| G · F with random-initialized trained head | 800.0 | 116.0 | 191.7 | 357.3 | 42.2% | 38.3% | 83.0% | 53.4% |

**Validation cutoff**

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M7 G rebuilt | 277.7 | 58.3 | 55.7 | 114.7 | 17.9% | 22.3% | 86.7% | 60.1% |
| E · Paired strengths + joint calibration | 547.7 | 97.7 | 107.3 | 190.3 | 30.6% | 30.8% | 85.6% | 57.3% |
| F · E + generated-answer training | 345.3 | 63.3 | 70.3 | 134.0 | 20.5% | 23.8% | 86.4% | 59.0% |
| G · F with random-initialized trained head | 53.7 | 9.3 | 9.7 | 17.7 | 3.2% | 11.9% | 88.2% | 63.0% |

| Arm | Strict AUROC | Harm AUROC | Strict Brier | Harm Brier | Mean strict probability | Observed strict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.538 | 0.561 | 0.320 | 0.185 | 0.553 | 0.185 |
| E | 0.509 | 0.573 | 0.151 | 0.160 | 0.164 | 0.174 |
| F | 0.493 | 0.566 | 0.152 | 0.169 | 0.170 | 0.176 |
| G | 0.618 | 0.598 | 0.127 | 0.181 | 0.154 | 0.145 |

![Phase 83 · Independent evaluation · 1](figures/83-1.png)

Source: master notebook, cells 331–332 (one-based). [Date provenance](README.md#dates).
