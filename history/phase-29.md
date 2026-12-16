[All phases](README.md) · Milestone 3 · Phase 29

# What changes when strength alone varies?

We added 2,000 real BF16 interventions on 100 earlier training subjects. Each subject received five groups of four trials. The same layer, matrix, gradient direction parameters and sparsity were retained within each group. The strength setting varied. One group used an up-projection. Four used down-projections covering early, middle and late layers. Every trial restored the original tensor exactly.

There were 203 strict successes and 947 harmful actions. On 50 subjects at least one action worked and another failed. The registered expansion rule called for more training cases only below 20 such subjects. Changing strength alone changed strict success in **90 of 500 groups** and harm in **165**. These are training examples.

We retained 1,600 earlier randomized trials from 400 training subjects. We also reversed the request for 20 training and 12 validation cases whose original answers already won on both wordings. These clean controls were used to teach or check abstention. The reference for doing nothing has zero edit reward. A case with no success among the sampled actions may still admit a better edit.

*Historical record. Labels and evaluation panels can change between milestones.*

| Strength control | Strict / 500 | Harmful / 500 | Lost | Mean applied scale |
| --- | ---: | ---: | ---: | ---: |
| −2.00 | 45 | 151 | 292 | 0.361 |
| −0.70 | 62 | 206 | 525 | 0.653 |
| +0.45 | 49 | 281 | 912 | 1.129 |
| +1.80 | 47 | 309 | 1133 | 1.491 |

First strength group with a change in strict outcome, in collection order.

| Training ID | Matrix | Scale | Entries | Hidden margin | Strict | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 118 | 0 down | 0.356 | 4,873,971 | -1.62 → -0.62 | 0 | 0 |
| 118 | 0 down | 0.645 | 5,370,890 | -1.62 → -0.75 | 0 | 0 |
| 118 | 0 down | 1.115 | 5,601,378 | -1.62 → -0.12 | 0 | 0 |
| 118 | 0 down | 1.472 | 5,664,153 | -1.62 → +0.19 | 1 | 0 |

![Phase 29 · What changes when strength alone varies? · 1](figures/29-1.png)

Source: master notebook, cells 170–171 (one-based). [Date provenance](README.md#dates).
