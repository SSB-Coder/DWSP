[All phases](README.md) · Milestone 7 · Phase 68

# Can d1 anticipate success and harm?

G predicted 56.0% strict success and 6.3% harm. The measured rates were 20.3% and 23.2%. These rates include all proposals, even the ones the model ranked below the cutoff. An AUROC of 0.5 means chance ranking. Smaller Brier scores indicate smaller probability errors.

The second table compares forecast and measured effects on 12 hidden interventions for each of 40 subjects. Effect rank is the mean within-subject Spearman correlation with absolute effect, with a subject bootstrap interval. We also measured the change in the target-versus-foil logit gap at layers 5, 11, 17 and 23. MAE is the mean absolute error on signed log-transformed changes. Final rank is the correlation across subjects at layer 23.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | Strict AUC | Harm AUC | Strict Brier | Harm Brier | Predicted strict | Actual strict | Predicted harm | Actual harm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.614 | 0.609 | 0.180 | 0.215 | 8.3% | 21.1% | 5.8% | 24.3% |
| B | 0.546 | 0.653 | 0.175 | 0.197 | 14.6% | 19.8% | 5.7% | 22.8% |
| D | 0.570 | 0.570 | 0.214 | 0.228 | 36.2% | 19.7% | 8.6% | 26.8% |
| E | 0.546 | 0.597 | 0.240 | 0.222 | 41.6% | 19.8% | 8.5% | 26.2% |
| F | 0.563 | 0.520 | 0.277 | 0.229 | 49.3% | 19.0% | 6.5% | 25.8% |
| G | 0.547 | 0.541 | 0.324 | 0.209 | 56.0% | 20.3% | 6.3% | 23.2% |
| H | 0.618 | 0.627 | 0.303 | 0.180 | 52.4% | 19.9% | 5.0% | 20.2% |

**Hidden intervention and trajectory checks on 40 subjects**

| Version | Effect rank (95% CI) | Change MAE | Zero-change MAE | Final rank |
| --- | ---: | ---: | ---: | ---: |
| A | 0.537 [0.461, 0.609] | 0.526 | 0.990 | 0.352 |
| B | 0.512 [0.438, 0.577] | 0.497 | 0.838 | 0.279 |
| D | 0.537 [0.461, 0.609] | 0.513 | 0.944 | 0.474 |
| E | 0.537 [0.461, 0.609] | 0.498 | 0.972 | 0.486 |
| F | 0.537 [0.461, 0.609] | 0.506 | 0.925 | 0.449 |
| G | 0.537 [0.461, 0.609] | 0.496 | 0.933 | 0.504 |
| H | 0.512 [0.438, 0.577] | 0.530 | 0.859 | 0.259 |

![Phase 68 · Can d1 anticipate success and harm? · 1](figures/68-1.png)

Source: master notebook, cells 285–286 (one-based). [Date provenance](README.md#dates).
