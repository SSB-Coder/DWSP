[All phases](README.md) · Milestone 4 · Phase 37

# Predicting the first token from a partial trace

Given the subject and relation marker and the two prompt slots through the indicated depth, the controller predicts which of two first tokens Qwen favors at the final layer. We zero all 52 older features and generated positions. Traces come from a causal replay. The deepest partial trace ends one layer early.

Only 4 of 200 favor the requested token. There were three positives among 400 training subjects. We taught both candidate orders. At test we exchange candidate logits and negate their differences for 100 randomly chosen subjects, then flip those labels. E has no candidate logits. Check original-order AUROC and the majority accuracy of 98.0% to judge whether predictions distinguish cases. A tie counts toward the old token. The intermediate Qwen logit gap alone achieves 0.978 balanced AUROC at 23 layers. This exploratory comparison helps explain why the late prediction task can be easy.

*Historical record. Labels and evaluation panels can change between milestones.*

| Controller | 6 layers | 12 layers | 18 layers | 23 layers | Original order at 23 | Accuracy at 23 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D · Numerical + trace | 0.806 | 0.760 | 0.928 | 0.983 | 0.794 | 91.7% |
| E · Activations | 0.477 | 0.478 | 0.478 | 0.475 | 0.595 | 58.3% |
| F · Add logits | 0.789 | 0.767 | 0.920 | 0.975 | 0.858 | 92.8% |
| G · Full trace | 0.777 | 0.756 | 0.918 | 0.974 | 0.838 | 94.7% |
| H · Interventions | 0.778 | 0.754 | 0.921 | 0.974 | 0.837 | 94.0% |
| I · d1 + feedback | 0.779 | 0.754 | 0.921 | 0.974 | 0.835 | 94.0% |
| J · Random + feedback | 0.803 | 0.756 | 0.926 | 0.982 | 0.802 | 86.2% |
| Direct lens (exploratory) | 0.647 | 0.596 | 0.907 | 0.978 | 0.788 | 90.5% |

![Phase 37 · Predicting the first token from a partial trace · 1](figures/37-1.png)

Source: master notebook, cells 194–195 (one-based). [Date provenance](README.md#dates).
