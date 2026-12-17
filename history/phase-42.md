[All phases](README.md) · Milestone 4 · Phase 42

# Can d1 anticipate success and harm?

Forecasts were saved before testing. We scored every proposed edit to avoid measuring prediction quality only on selected cases. AUROC measures ranking, with chance at 0.5. The Brier score measures squared probability error, where smaller is better. C has no learned forecast. The harm AUROC for I is only 0.561. Ranking the size of a short activation intervention and predicting damage to related facts are different tasks.

*Historical record. Labels and evaluation panels can change between milestones.*

| Model | Strict AUC | Harm AUC | Strict Brier | Harm Brier | Est. strict | Est. harm | Actual strict | Actual harm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Previous d1 | 0.531 | 0.541 | 0.086 | 0.154 | 0.035 | 0.065 | 0.092 | 0.175 |
| B · Previous random | 0.602 | 0.643 | 0.105 | 0.226 | 0.087 | 0.078 | 0.112 | 0.273 |
| D · Numerical + trace | 0.614 | 0.671 | 0.121 | 0.246 | 0.220 | 0.195 | 0.122 | 0.372 |
| E · Activations | 0.704 | 0.530 | 0.107 | 0.181 | 0.101 | 0.108 | 0.123 | 0.212 |
| F · Add logits | 0.626 | 0.587 | 0.101 | 0.197 | 0.101 | 0.098 | 0.115 | 0.233 |
| G · Full trace | 0.610 | 0.549 | 0.103 | 0.283 | 0.121 | 0.072 | 0.108 | 0.327 |
| H · Interventions | 0.664 | 0.584 | 0.092 | 0.266 | 0.134 | 0.087 | 0.097 | 0.317 |
| I · d1 + feedback | 0.669 | 0.561 | 0.090 | 0.224 | 0.047 | 0.045 | 0.097 | 0.245 |
| J · Random + feedback | 0.619 | 0.680 | 0.084 | 0.249 | 0.059 | 0.081 | 0.088 | 0.300 |

![Phase 42 · Can d1 anticipate success and harm? · 1](figures/42-1.png)

Source: master notebook, cells 204–205 (one-based). [Date provenance](README.md#dates).
