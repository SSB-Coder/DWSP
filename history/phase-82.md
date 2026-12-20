[All phases](README.md) · Milestone 9 · Phase 82

# Locked design and power

**One confirmatory question.** Does initializing the decision head from d1-Omni improve the number of strict successes per 100 selected CounterFact edits? The 600M request encoder is pretrained in both arms. A reconstructs the earlier policy, E adds strength training and calibration, F adds answer supervision, and G repeats F with a trained random-initialized head.

**Power before testing.** The prior 400 subjects gave a paired standard deviation of 41.55 points after scaling to 100 selected edits. The normal approximation for a two-sided 5% test and 80% power gives 543 subjects for five points, or 4.12 points at 800. This planning calculation assumes similar dispersion. A small effect can remain unresolved.

**Separation.** The training data include 400 earlier subjects and 20 reversed examples. Three-strength training reuses 480 measured edits on 160 training requests. Feedback runs anew for M and N. Forty validation subjects calibrate risks. A further 40 plus 20 reversed examples set optional score cutoffs. The 800 CounterFact subjects pass eligibility filters including initial rewrite failure. Ranks were locked before test edits. Sampling excludes known subject strings, not every alias or related entity.

*Historical record. Labels and evaluation panels can change between milestones.*

| Panel | Unique items | Evaluation |
| --- | ---: | ---: |
| CounterFact | 800 | 400 selected per seed and arm, all 800 measured |
| Matched editors | 200 of 800 | All forced on identical subjects |
| CounterFact generation | 100 of 800 | Source, hidden rephrase, two neighbors |
| zsRE | 200 | 100 selected per seed and arm |
| MQuAKE | 50 | One rewrite and three multi-hop prompts each |
| MMLU-Pro | 140 | 10 per category, repeated on 3 edits |
| BoolQ | 3,270 | Original d1 and two shared heads |

| Seed | M drift | N drift | Feedback edits | Validation proposals | Test proposals |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2101 | 5.845758 | 6.113957 | 512 | 400 | 4200 |
| 2107 | 5.347773 | 6.170554 | 512 | 400 | 4200 |
| 2111 | 5.772118 | 6.119691 | 512 | 400 | 4200 |

![Phase 82 · Locked design and power · 1](figures/82-1.png)

Source: master notebook, cells 329–330 (one-based). [Date provenance](README.md#dates).
