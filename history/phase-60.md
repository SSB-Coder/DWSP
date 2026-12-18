[All phases](README.md) · Milestone 6 · Phase 60

# What happened in controlled training edits?

On training subjects the low-dose sparse edit in early layers achieved 17 strict successes, with 18 harmful edits. A higher dose produced 22 successes and 41 harmful edits. Direct high-dose changes in later layers produced zero strict successes and harmed 118 of 128 requests.

We reused 5,196 historical development trials, including clean cases, and 1,200 intervention labels. Each new supervised controller trains on the common data. Sparse and direct versions also receive 768 measured examples of their own update family. For each of 128 training subjects we sampled one early and one later layer. We varied dose, reversed group preferences for sparse updates or reversed input coefficients for direct updates. All 1,536 new interventions were restored separately. The edits here are training data.

*Historical record. Labels and evaluation panels can change between milestones.*

| Layer range | Update | Contrast | Strict / 128 | Harmful | Lost | Entries (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–5 | sparse | low | 17 | 18 | 27 | 3.44 |
| 0–5 | sparse | high | 22 | 41 | 83 | 3.70 |
| 0–5 | sparse | high · reversed scores | 22 | 44 | 88 | 3.70 |
| 0–5 | direct | low | 9 | 25 | 40 | 8.77 |
| 0–5 | direct | high | 9 | 60 | 144 | 10.37 |
| 0–5 | direct | high · reversed scores | 0 | 0 | 0 | 10.37 |
| 6–23 | sparse | low | 3 | 68 | 153 | 3.38 |
| 6–23 | sparse | high | 7 | 104 | 360 | 3.68 |
| 6–23 | sparse | high · reversed scores | 7 | 106 | 348 | 3.68 |
| 6–23 | direct | low | 1 | 103 | 481 | 8.32 |
| 6–23 | direct | high | 0 | 118 | 665 | 10.02 |
| 6–23 | direct | high · reversed scores | 0 | 0 | 0 | 10.02 |

![Phase 60 · What happened in controlled training edits? · 1](figures/60-1.png)

Source: master notebook, cells 256–257 (one-based). [Date provenance](README.md#dates).
