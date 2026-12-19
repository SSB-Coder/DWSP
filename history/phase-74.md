[All phases](README.md) · Milestone 8 · Phase 74

# What changed when only edit strength varied?

We selected 160 training subjects from the earlier feedback panel without using test performance. For each subject we replayed a single sparse proposal from the first Milestone 7 seed, alternating between the two parent heads. Only its strength control changed, from −1.1 through 0 to +1.1. The actual update scale depends on the layer norm. Qwen’s original weights were restored after each trial.

Each strength has 160 observations. Strict success requires the requested answer to beat the original on the source and a newly corrected rephrase with no lost preferences among eight neighboring facts. The prefix columns count actual 12-token greedy completions starting with the target. Two of those eight neighbors were also generated. The training records preserve prompts, completions, exact controls, weight changes, before-and-after scores and internal gaps at four layers.

Going from middle to high increased source prefix matches from 18 to 31. Strict successes stayed at 20 and harmful edits rose from 59 to 70. These paired examples were used only in training.

*Historical record. Labels and evaluation panels can change between milestones.*

| Setting | Mean scale | Strict | Harmful | Lost facts | Source prefix | Rephrase prefix | Both prefixes | Lost prefixes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | 0.525 | 17 | 39 | 63 | 10 | 4 | 3 | 6 |
| Middle | 0.934 | 20 | 59 | 129 | 18 | 14 | 10 | 14 |
| High | 1.344 | 20 | 70 | 184 | 31 | 21 | 11 | 17 |

**Training subjects where changing the strength changed the outcome**

| Outcome | Subjects out of 160 |
| --- | ---: |
| Strict success | 20 |
| Harmful edit | 31 |
| Number of facts lost | 59 |
| Generated source or rephrase match | 35 |

![Phase 74 · What changed when only edit strength varied? · 1](figures/74-1.png)

Source: master notebook, cells 305–306 (one-based). [Date provenance](README.md#dates).
