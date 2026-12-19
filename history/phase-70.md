[All phases](README.md) · Milestone 7 · Phase 70

# Do revisions help when the requests stay fixed?

G raised its own score on 374.7 of 400 proposals per seed. The net change was +2.3 strict successes and -11.7 harmful edits. Most increases in the score therefore did not produce a new strict success.

F, G and H could take two additional gradient steps on their forecast, with separate normalized steps of 0.22 for parent controls and group scores. A step was kept only when predicted utility rose. Hidden test answers never guided revision. D and E provide matched unrevised comparisons for F and G. H has no separate unrevised outcome arm. Negative net harm or lost facts means fewer failures.

*Historical record. Labels and evaluation panels can change between milestones.*

| Pair | Score rose | New layer | Strict gained | Strict lost | New harm | Harm avoided | Net strict | Net harm | Net lost facts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D → F | 381.7 | 128.7 | 11.3 | 14.0 | 17.3 | 21.3 | -2.7 | -4.0 | -11.7 |
| E → G | 374.7 | 130.0 | 12.7 | 10.3 | 14.3 | 26.0 | 2.3 | -11.7 | -25.7 |

**All proposals executed on the same 400 subjects**

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D · Complete sparse action | 400.0 | 78.7 | 107.0 | 195.7 | 52.6% | 46.8% | 80.2% | 53.6% |
| E · Complete + contrastive | 400.0 | 79.0 | 104.7 | 192.7 | 52.3% | 46.0% | 80.3% | 53.8% |
| F · Complete + revision | 400.0 | 76.0 | 103.0 | 184.0 | 50.7% | 46.6% | 80.6% | 53.9% |
| G · Contrastive + revision | 400.0 | 81.3 | 93.0 | 167.0 | 51.5% | 45.7% | 81.1% | 54.4% |
| H · Matched random G | 400.0 | 79.7 | 80.7 | 145.3 | 47.2% | 43.2% | 81.6% | 56.3% |

![Phase 70 · Do revisions help when the requests stay fixed? · 1](figures/70-1.png)

Source: master notebook, cells 289–290 (one-based). [Date provenance](README.md#dates).
