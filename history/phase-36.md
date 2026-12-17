[All phases](README.md) · Milestone 4 · Phase 36

# What Qwen does while answering

For each prompt we recorded the subject end, prompt end and up to four generated tokens. A short completion repeats its last slot. Each layer has 32 values per position summarizing activations, attention or recurrent mixing, target logits and weighted channel groups. The lens applies Qwen’s final normalization and output weights at each layer. Intermediate readings are diagnostic. The pilot used 20 training cases.

An exact equality check stopped collection after 40 saved traces. We resumed at the next batch, checked the relative norm discrepancy (maximum 0.000095) and used the actual normalized state for the final layer. The greedy check compares cached generation with full-sequence replay. They disagreed in 3 of 840 traces. The logit check compares two ways to project the replay state. The heatmap shows the first preselected intervention subject.

*Historical record. Labels and evaluation panels can change between milestones.*

| Panel | Traces | Greedy matches | Mean relative error | Max logit error | Prefer new token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 400 | 400 | 2.0% | 0 | 3 |
| Validation | 80 | 79 | 2.0% | 0 | 0 |
| CounterFact | 200 | 200 | 2.0% | 0 | 4 |
| zsRE | 100 | 98 | 2.1% | 0 | 55 |
| MQuAKE | 20 | 20 | 2.0% | 0 | 0 |
| Clean controls | 40 | 40 | 2.0% | 0 | 40 |

![Phase 36 · What Qwen does while answering · 1](figures/36-1.png)

Source: master notebook, cells 192–193 (one-based). [Date provenance](README.md#dates).
