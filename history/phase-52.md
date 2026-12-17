[All phases](README.md) · Milestone 5 · Phase 52

# Can it predict success and damage?

Each policy forecast the outcomes of its own proposals before testing. We measured every proposal including skipped ones. An AUROC of 0.5 corresponds to chance ranking. Smaller Brier scores mean lower squared probability error. C has no learned forecast. An easy-to-predict action can still be ineffective.

*Historical record. Labels and evaluation panels can change between milestones.*

| Model | Strict AUC | Harm AUC | Strict Brier | Harm Brier | Est. strict | Est. harm | Actual strict | Actual harm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M4 full trace | 0.632 | 0.660 | 0.160 | 0.224 | 0.051 | 0.048 | 0.175 | 0.250 |
| B · M4 activations | 0.640 | 0.593 | 0.170 | 0.196 | 0.110 | 0.110 | 0.205 | 0.237 |
| D · Numeric graph | 0.503 | 0.699 | 0.175 | 0.240 | 0.219 | 0.177 | 0.198 | 0.357 |
| E · Structure | 0.580 | 0.607 | 0.161 | 0.220 | 0.111 | 0.094 | 0.192 | 0.267 |
| F · Weights | 0.519 | 0.619 | 0.162 | 0.227 | 0.125 | 0.092 | 0.190 | 0.277 |
| G · Activations | 0.594 | 0.581 | 0.144 | 0.234 | 0.117 | 0.098 | 0.172 | 0.282 |
| H · Gradients | 0.584 | 0.620 | 0.163 | 0.219 | 0.106 | 0.090 | 0.193 | 0.263 |
| I · Interventions | 0.561 | 0.637 | 0.162 | 0.208 | 0.110 | 0.102 | 0.190 | 0.260 |
| J · Interference | 0.556 | 0.602 | 0.163 | 0.247 | 0.128 | 0.103 | 0.193 | 0.303 |
| K · Graph + feedback | 0.590 | 0.544 | 0.153 | 0.241 | 0.037 | 0.068 | 0.165 | 0.273 |
| L · Random + feedback | 0.580 | 0.692 | 0.155 | 0.199 | 0.051 | 0.056 | 0.167 | 0.230 |

![Phase 52 · Can it predict success and damage? · 1](figures/52-1.png)

Source: master notebook, cells 232–233 (one-based). [Date provenance](README.md#dates).
