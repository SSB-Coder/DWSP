[All phases](README.md) · Milestone 6 · Phase 61

# Can d1 predict the outcome?

On all proposals M estimated a 5.9% chance of damaging a neighboring fact on average. Actual damage occurred in 19.8%. The corresponding success predictions averaged 7.5% against 19.8% observed.

Forecasts were committed before testing. We scored all 400 proposals per run, including skipped ones. An AUROC of 0.5 is chance ranking. Lower Brier scores indicate better probability estimates. J through N add an outcome predictor and put extra weight on harm, strict success and trajectory loss. The controller makes two revisions using learned estimates. The forecast uses the parent controls and density, without seeing all 32 child scores.

Separately we measured 12 hidden interventions on each of 40 subjects, including group suppression, mixer suppression and restoration of the clean subject state. Impact rank compares the order of absolute effects within each subject. Change error compares predicted and observed signed log changes at depths 6, 12, 18 and 24 after an actual edit. Final rank compares depth 24 across subjects.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | Strict AUC | Harm AUC | Strict Brier | Harm Brier | Expected strict | Expected harm | Actual strict | Actual harm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M4 activations | 0.594 | 0.551 | 0.156 | 0.176 | 0.110 | 0.116 | 0.185 | 0.208 |
| B · M5 graph d1 | 0.562 | 0.585 | 0.166 | 0.219 | 0.037 | 0.071 | 0.178 | 0.255 |
| D · M5 graph random | 0.528 | 0.672 | 0.154 | 0.207 | 0.053 | 0.057 | 0.167 | 0.238 |
| E · Expanded d1 | 0.565 | 0.616 | 0.172 | 0.208 | 0.128 | 0.101 | 0.208 | 0.251 |
| F · Expanded random | 0.537 | 0.703 | 0.163 | 0.213 | 0.152 | 0.141 | 0.182 | 0.295 |
| G · Full d1 head | 0.539 | 0.605 | 0.166 | 0.231 | 0.147 | 0.096 | 0.199 | 0.277 |
| H · Full random head | 0.548 | 0.644 | 0.164 | 0.235 | 0.172 | 0.131 | 0.183 | 0.311 |
| I · Dynamic graph | 0.562 | 0.609 | 0.168 | 0.214 | 0.125 | 0.102 | 0.203 | 0.262 |
| J · Outcome prediction | 0.556 | 0.652 | 0.167 | 0.216 | 0.164 | 0.150 | 0.202 | 0.290 |
| K · Sparse groups | 0.523 | 0.604 | 0.171 | 0.204 | 0.266 | 0.191 | 0.187 | 0.278 |
| L · Direct rank one | 0.582 | 0.713 | 0.072 | 0.220 | 0.144 | 0.106 | 0.062 | 0.285 |
| M · Combined d1 | 0.580 | 0.652 | 0.174 | 0.173 | 0.075 | 0.059 | 0.198 | 0.198 |
| N · Combined random | 0.635 | 0.697 | 0.148 | 0.156 | 0.147 | 0.061 | 0.173 | 0.187 |

| Version | Impact rank [95%] | Change error | Zero error | Final rank |
| --- | ---: | ---: | ---: | ---: |
| E | 0.476 [0.381, 0.569] | 0.577 | 1.065 | 0.230 |
| F | 0.536 [0.452, 0.612] | 0.527 | 1.056 | 0.577 |
| G | 0.543 [0.461, 0.622] | 0.593 | 1.101 | 0.227 |
| H | 0.480 [0.397, 0.558] | 0.494 | 1.025 | 0.691 |
| I | 0.477 [0.383, 0.568] | 0.574 | 1.064 | 0.323 |
| J | 0.508 [0.418, 0.596] | 0.588 | 1.079 | 0.305 |
| K | 0.540 [0.455, 0.622] | 0.530 | 1.000 | 0.271 |
| L | 0.536 [0.453, 0.616] | 1.548 | 1.885 | -0.116 |
| M | 0.520 [0.431, 0.607] | 0.499 | 0.914 | 0.244 |
| N | 0.489 [0.411, 0.562] | 0.454 | 0.768 | 0.487 |

![Phase 61 · Can d1 predict the outcome? · 1](figures/61-1.png)

Source: master notebook, cells 258–259 (one-based). [Date provenance](README.md#dates).
