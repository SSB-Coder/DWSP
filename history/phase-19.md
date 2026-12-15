[All phases](README.md) · Milestone 1 · Phase 19

# Persistence

**Most isolated successes survived ten edits**

The test applied precomputed patches in ten sequences of ten subjects per policy. F retained 13 of its 15 isolated successes. H retained 17 of 18. Other cases became successful in sequence, bringing the final counts to 19 and 21. The two policies lost 34 and 50 nearby prompts at the end.

Reloading the saved sequences reproduced all 200 final subject checks with zero measured drift. The patches were fixed in advance. This checks replay and interference over ten updates. An editor that replans after each change remains untested.

*Historical record. Labels and evaluation panels can change between milestones.*

| Policy | Strict isolated | Strict on arrival | Strict at 10 | Isolated retained | Arrival retained | Final lost prompts |
|---|---:|---:|---:|---:|---:|---:|
| F | 15 | 19 | 19 | 13/15 | 16/19 | 34 |
| H | 18 | 23 | 21 | 17/18 | 21/23 | 50 |

| Policy | Sequence | Strict isolated | Strict on arrival | Strict at 10 | Isolated still strict | Lost prompts at 10 |
|---|---:|---:|---:|---:|---:|---:|
| F | 1 | 1 | 1 | 1 | 1 | 1 |
| F | 2 | 3 | 3 | 2 | 2 | 9 |
| F | 3 | 2 | 2 | 1 | 1 | 7 |
| F | 4 | 1 | 2 | 2 | 1 | 5 |
| F | 5 | 1 | 1 | 2 | 1 | 0 |
| F | 6 | 1 | 2 | 3 | 1 | 4 |
| F | 7 | 1 | 3 | 2 | 1 | 0 |
| F | 8 | 1 | 1 | 1 | 1 | 2 |
| F | 9 | 2 | 2 | 2 | 2 | 3 |
| F | 10 | 2 | 2 | 3 | 2 | 3 |
| H | 1 | 2 | 2 | 2 | 2 | 2 |
| H | 2 | 4 | 4 | 3 | 3 | 7 |
| H | 3 | 2 | 2 | 2 | 2 | 9 |
| H | 4 | 1 | 2 | 2 | 1 | 7 |
| H | 5 | 2 | 3 | 3 | 2 | 1 |
| H | 6 | 1 | 3 | 3 | 1 | 7 |
| H | 7 | 1 | 2 | 1 | 1 | 5 |
| H | 8 | 2 | 2 | 2 | 2 | 2 |
| H | 9 | 1 | 1 | 1 | 1 | 4 |
| H | 10 | 2 | 2 | 2 | 2 | 6 |

| Model | Edits | Original wording | Rephrased | Locality | Strict | Lost tokens | Free edits | Free strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0 | 28.5% | 25.1% | 32.0% | 0 | 0 | 0 | 0 |
| A | 50 | 48.6% | 37.1% | 31.4% | 5 | 6 | 2 | 0 |
| B | 50 | 27.5% | 24.9% | 32.3% | 0 | 1 | 96 | 0 |
| C | 50 | 33.3% | 29.7% | 32.2% | 0 | 1 | 2 | 0 |
| D | 50 | 33.8% | 29.8% | 32.2% | 0 | 1 | 2 | 0 |
| E | 50 | 33.6% | 29.6% | 32.0% | 0 | 1 | 2 | 0 |
| F | 50 | 32.4% | 29.2% | 32.1% | 0 | 0 | 0 | 0 |
| G | 50 | 32.2% | 28.8% | 31.9% | 0 | 2 | 0 | 0 |
| S | 50 | 32.0% | 28.3% | 32.5% | 0 | 0 | 0 | 0 |
| H | 50 | 32.8% | 29.8% | 32.2% | 0 | 0 | 0 | 0 |
| I | 50 | 32.6% | 30.3% | 32.2% | 0 | 1 | 0 | 0 |

| d1 text scorer | Correct / 3270 | Accuracy |
|---|---:|---:|
| Original · B | 2409 | 73.7% |
| Previous selector · A | 1563 | 47.8% |
| Supervised · C, D, E | 2410 | 73.7% |
| Bandit · F, S, H, I | 2410 | 73.7% |

| System | MMLU-Pro accuracy | Lost of 840 responses | Gained |
|---|---:|---:|---:|
| Original | 33.9% | — | — |
| A | 33.5% | 5 | 1 |
| B | 34.2% | 7 | 9 |
| C | 33.3% | 12 | 7 |
| D | 33.1% | 12 | 5 |
| E | 33.5% | 10 | 6 |
| F | 33.3% | 11 | 6 |
| G | 33.5% | 9 | 5 |
| S | 33.1% | 11 | 4 |
| H | 33.8% | 9 | 8 |
| I | 33.5% | 11 | 7 |

![Phase 19 · Persistence · 1](figures/19-1.png)

![Phase 19 · Persistence · 2](figures/19-2.png)

Source: master notebook, cells 119–123 (one-based). [Date provenance](README.md#dates).
