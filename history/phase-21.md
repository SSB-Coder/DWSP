[All phases](README.md) · Milestone 2 · Phase 21

# What changes when d1 sees more evidence?

We added 16 features to the 36 original measurements. Four contrast activation and gradient sensitivity with the subject’s layer average, four compare adjacent layers and eight measure overlap between activation and reference groups. The smaller feature set uses the same input projection with the added columns zeroed.

Across all three seeds, removing the text representation changed only 5 of 600 layer choices. The expanded model chose layer 0 on **546 of 600** first choices. For context, in the randomized training records layer 0 caused harm in 11 of 66 trials and layer 23 in 65 of 67 trials. The reward penalized those losses. Position may also have encouraged a shortcut. These measurements do not identify a unique cause. The heatmap shows percentages per row across fresh subjects and seeds. Cells below half a percent are unlabeled.

*Historical record. Labels and evaluation panels can change between milestones.*

| Policy | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 36 features | 100.0 | 17.7 | 12.0 | 13.0 | 19.5% | 20.2% | 87.1% |
| Supervised d1 | 100.0 | 14.0 | 10.3 | 11.3 | 15.5% | 18.0% | 87.1% |

| Policy | Layer differs from native / 600 | Distinct layers | Layer 0 / 600 | Mode |
| --- | ---: | ---: | ---: | ---: |
| 36 features | 105 | 7 | 472 | 0 |
| Supervised d1 | 0 | 4 | 546 | 0 |
| No request | 5 | 4 | 547 | 0 |
| Shuffled request | 7 | 4 | 545 | 0 |
| Rotated layers | 600 | 4 | 0 | 11 |

![Phase 21 · What changes when d1 sees more evidence? · 1](figures/21-1.png)

Source: master notebook, cells 146–147 (one-based). [Date provenance](README.md#dates).
