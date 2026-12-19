[All phases](README.md) · Milestone 8 · Phase 77

# What changed inside Qwen?

The 24 Qwen layers each have 32 channel groups. The learned controls determine the layer, select 4–16 groups of 192 inputs each and set the magnitude and mixing coefficients. A fixed executor constructs the rank-one update from activations and gradients and writes it to a down projection. Every edit was reversed. This design still constrains the matrices and update family available to d1.

Proposal counts pool all three seeds. Up counts up-projection edits. Scale, measured L2 change, change relative to the original matrix and changed entries in millions are averages over selected edits. Revised layer is the fraction of selections that switched layer during revision. Score gain measures change before calibration.

On a 40-subject subset of the held-out panel, 12 hidden interventions per subject measured the effect of disturbing internal activations. Effect rank is the mean within-subject Spearman correlation with absolute measured effects, with a subject bootstrap interval. We also measured changes to the target versus foil gap at layers 5, 11, 17 and 23. Errors use signed log-transformed changes. Final rank compares predictions with actual changes at layer 23.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | Proposals | Up | Layer 0 | Layers used | Scale | Change L2 | Relative L2 | Entries (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1200 | 0 | 115 | 24 | 0.965 | 0.965 | 3.3% | 2.92 |
| B | 1200 | 0 | 227 | 20 | 0.858 | 0.859 | 3.0% | 3.25 |
| C | 1200 | 0 | 115 | 24 | 0.986 | 0.987 | 3.4% | 2.96 |
| D | 1200 | 0 | 115 | 24 | 0.968 | 0.969 | 3.3% | 2.93 |
| E | 1200 | 0 | 117 | 22 | 0.973 | 0.973 | 3.3% | 2.88 |
| F | 1200 | 0 | 107 | 21 | 0.998 | 0.998 | 3.4% | 2.96 |
| G | 1200 | 0 | 125 | 23 | 0.828 | 0.828 | 2.8% | 3.12 |

| Version | Revised layer | Score gain | Intervention rank (95% CI) | Change MAE | Zero-change MAE | Final rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 26.5% | 0.326 | 0.566 [0.487, 0.641] | 0.444 | 0.920 | 0.204 |
| B | 20.3% | 0.338 | 0.529 [0.450, 0.606] | 0.496 | 0.919 | 0.263 |
| C | 25.2% | 0.320 | 0.566 [0.487, 0.641] | 0.444 | 0.920 | 0.204 |
| D | 26.0% | 0.325 | 0.566 [0.487, 0.641] | 0.444 | 0.920 | 0.204 |
| E | 25.7% | 0.306 | 0.566 [0.487, 0.641] | 0.461 | 0.910 | 0.207 |
| F | 24.8% | 0.329 | 0.566 [0.487, 0.641] | 0.469 | 0.934 | 0.237 |
| G | 16.7% | 0.313 | 0.529 [0.450, 0.606] | 0.470 | 0.778 | 0.109 |

![Phase 77 · What changed inside Qwen? · 1](figures/77-1.png)

Source: master notebook, cells 311–312 (one-based). [Date provenance](README.md#dates).
