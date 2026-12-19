[All phases](README.md) · Milestone 8 · Phase 81

# Did other abilities survive the edit?

The MQuAKE sample contains 50 single-rewrite cases. First measures direct rewrite prefix matches. Any counts subjects with at least one accepted multi-hop prefix. Total counts correct multi-hop prefixes among 150 questions. Every selected strict zsRE success was independently replayed and tested with free generation on the source, rephrase and locality prompt.

On MMLU-Pro we used next-letter scoring for ten fresh questions in each of 14 categories. Three separate edits were applied to Qwen, each tested against the same 140 questions. The unedited model scored 50/140. Lost and gained show correctness flips across 420 paired observations. The individual columns use CounterFact case IDs. The baseline scored 50/140 on the first evaluation and was checked again after rollback of each block. A, C and D share the same patch and therefore the same forced responses. BoolQ measures the original and two adapted d1 heads on all 3,270 validation examples. Controllers sharing a head share its score. These are study-specific retention tests, not official leaderboard evaluations.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | MQ first | MQ any | MQ total | MMLU right | Lost | Gained | Δ pp | BoolQ right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 0 | 0 | 0 | 150 | 0 | 0 | +0.00 | 2409 |
| A | 8 | 0 | 0 | 154 | 1 | 5 | +0.95 | 2374 |
| B | 3 | 0 | 0 | 154 | 0 | 4 | +0.95 | 1937 |
| C | 8 | 0 | 0 | 154 | 1 | 5 | +0.95 | 2374 |
| D | 8 | 0 | 0 | 154 | 1 | 5 | +0.95 | 2374 |
| E | 8 | 0 | 0 | 152 | 1 | 3 | +0.48 | 2374 |
| F | 8 | 0 | 0 | 153 | 0 | 3 | +0.71 | 2374 |
| G | 6 | 0 | 0 | 154 | 2 | 6 | +0.95 | 1937 |

**MMLU-Pro counts per edit, 140 questions per column**

| Version | 20157 | 21010 | 10625 |
| --- | ---: | ---: | ---: |
| Before | 50 | 50 | 50 |
| A | 50 | 53 | 51 |
| B | 51 | 51 | 52 |
| C | 50 | 53 | 51 |
| D | 50 | 53 | 51 |
| E | 52 | 50 | 50 |
| F | 50 | 52 | 51 |
| G | 52 | 52 | 50 |

**Open generation on every selected strict zsRE hit**

No selected hits.

**Registered targets**

| F · primary version | Target | Measured | Result |
| --- | ---: | ---: | ---: |
| Strict / 100 | ≥ 30 | 15.8 | Missed |
| Harmful / 100 | ≤ 15 | 20.3 | Missed |
| Neighbors lost / 100 | ≤ 20 | 35.5 | Missed |
| Intervention rank correlation | ≥ 0.70 | 0.566 | Missed |
| Strict AUROC | ≥ 0.80 | 0.478 | Missed |
| Harm AUROC | ≥ 0.80 | 0.569 | Missed |
| Final change rank | ≥ 0.60 | 0.237 | Missed |
| zsRE strict / 100 | ≥ 20 | 0.0 | Missed |
| New strict + both generated / 100 | ≥ 10 | 1 | Missed |
| F minus G strict | 95% lower bound > 0 | -0.2 [-4.3, +3.8] | Missed |

![Phase 81 · Did other abilities survive the edit? · 1](figures/81-1.png)

Source: master notebook, cells 319–320 (one-based). [Date provenance](README.md#dates).
