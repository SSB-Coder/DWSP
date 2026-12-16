[All phases](README.md) · Milestone 3 · Phase 28

# Where did the earlier controller lose ground?

We rechecked the earlier 200 CounterFact subjects using the frozen Milestone 2 decisions. The two controllers selected the same subject 193 times across seeds. The pretrained head won 32 strict successes on those shared selections and the random head won 38. For the remaining 107 selections per head the counts were 10 and 25. The table splits successes by shared and exclusive subjects. A and B here refer to their original Milestone 2 checkpoints.

In the first seed we had measured the pretrained controller’s proposed edit for every subject. Using the random head’s selections with those same edits raised the count from 15 to 21. This is a retrospective diagnostic on one seed. We reserved new subjects to test whether the effect repeats.

*Historical record. Labels and evaluation panels can change between milestones.*

| Seed | Shared | Shared A | Shared B | A only | B only |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2101 | 62 | 10 | 11 | 5 | 10 |
| 2107 | 72 | 13 | 15 | 4 | 7 |
| 2111 | 59 | 9 | 12 | 1 | 8 |

| Selection policy | Edit policy | Strict / 100 |
| --- | ---: | ---: |
| A | A | 15 |
| B | A | 21 |
| B | B | 21 |

![Phase 28 · Where did the earlier controller lose ground? · 1](figures/28-1.png)

Source: master notebook, cells 168–169 (one-based). [Date provenance](README.md#dates).
