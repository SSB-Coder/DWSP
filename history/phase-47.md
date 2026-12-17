[All phases](README.md) · Milestone 5 · Phase 47

# Which groups are close in each graph?

Structure links all eight groups at the next layer. The weight graph uses absolute cosine similarity of mean down-projection columns. Activation and gradient edges use positive correlations of log activation norms and signed, compressed derivatives of the requested log probability with respect to group gates. The interference proxy correlates alignment with two reference prompts. It estimates shared usage and does not establish that a fact will be damaged.

Shared edges are the intersection divided by the union, ignoring strength. The causal and structural graphs overlap by 82.9%, compared with 2.6% for causal and weight similarity. Layer 10 group 0 illustrates the different meanings of closeness. Ties among equal structural neighbors are arbitrary.

*Historical record. Labels and evaluation panels can change between milestones.*

| Shared edges | Structure | Weight | Activation | Gradient | Causal | Interference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Structure | 1.000 | 0.027 | 0.094 | 0.030 | 0.829 | 0.116 |
| Weight | 0.027 | 1.000 | 0.032 | 0.017 | 0.026 | 0.028 |
| Activation | 0.094 | 0.032 | 1.000 | 0.040 | 0.094 | 0.225 |
| Gradient | 0.030 | 0.017 | 0.040 | 1.000 | 0.032 | 0.033 |
| Causal | 0.829 | 0.026 | 0.094 | 0.032 | 1.000 | 0.114 |
| Interference | 0.116 | 0.028 | 0.225 | 0.033 | 0.114 | 1.000 |

| Layer 10 · group 0 | Top destinations (layer/group) |
| --- | ---: |
| Structure | 11/7 (0.12), 11/6 (0.12), 11/5 (0.12), 11/4 (0.12) |
| Weight | 12/7 (0.14), 8/5 (0.13), 2/1 (0.13), 4/6 (0.13) |
| Activation | 7/4 (0.13), 8/2 (0.13), 8/0 (0.13), 9/2 (0.13) |
| Gradient | 2/4 (0.15), 5/5 (0.14), 12/3 (0.13), 4/2 (0.13) |
| Causal | 11/2 (0.13), 11/6 (0.13), 11/0 (0.13), 11/7 (0.13) |
| Interference | 9/7 (0.13), 10/1 (0.13), 11/5 (0.13), 10/4 (0.12) |

![Phase 47 · Which groups are close in each graph? · 1](figures/47-1.png)

Source: master notebook, cells 222–223 (one-based). [Date provenance](README.md#dates).
