[All phases](README.md) · Milestone 2 · Phase 24

# Does reinforcement improve the policy?

We compared supervised training, offline reward-weighted updates, a stronger penalty on neighboring losses and online feedback. The offline approaches initialized from the same supervised model within each seed. Their four additional epochs used the logged outcomes. The online policy sampled one action on each of 64 training subjects per seed, observed the complete answer and neighborhood scores and updated after every action.

The offline bandit reduced harmful edits from 10.3 to 6.3 per 100 edits. The paired change was −4.0 [−8.3, −0.7]. Its change in strict successes was +1.0 [−4.0, +6.0]. Evidence for reduced harm is stronger than evidence for increased success.

The online arm also changes the available edit operations and sparsity, so differences include more than the training objective. The selection rule maximized the average validation reward of the preferred logged layer minus mean squared forecast error. **Supervised d1** won among the four direct policies. We used the first predetermined seed, 2101, for focused tests. A logged layer’s randomized parameters can differ from the generated ones.

The random-head control is outside this four-way choice. Free thresholds used each checkpoint’s median validation score. A lower count of harmful edits at low coverage can result from skipping difficult subjects.

*Historical record. Labels and evaluation panels can change between milestones.*

### Matched budgets

| Policy | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous F | 100.0 | 18.0 | 14.0 | 22.0 | 20.0% | 22.5% | 86.8% |
| Supervised d1 | 100.0 | 14.0 | 10.3 | 11.3 | 15.5% | 18.0% | 87.1% |
| Offline bandit | 100.0 | 15.0 | 6.3 | 6.7 | 16.5% | 18.7% | 87.5% |
| Preservation | 100.0 | 13.7 | 7.0 | 7.3 | 15.0% | 18.0% | 87.4% |
| Online bandit | 100.0 | 12.3 | 5.7 | 6.3 | 12.7% | 17.2% | 87.4% |

### Validation cutoffs, with skipping allowed

| Policy | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous F | 95.0 | 17.0 | 13.0 | 21.0 | 19.0% | 22.0% | 86.9% |
| Supervised d1 | 91.3 | 13.0 | 9.3 | 9.7 | 13.8% | 17.3% | 87.2% |
| Offline bandit | 94.7 | 13.7 | 6.3 | 6.7 | 15.3% | 18.0% | 87.5% |
| Preservation | 97.7 | 12.0 | 7.0 | 7.3 | 14.0% | 17.0% | 87.4% |
| Online bandit | 90.0 | 11.3 | 4.7 | 5.0 | 11.0% | 16.5% | 87.5% |

### Training and selection

| Controller | Seed | Best epoch | Panel reward | Squared forecast error | Selection score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supervised d1 | 2101 | 6 | -0.1422 | 0.1454 | -0.2876 |
| Supervised d1 | 2107 | 10 | -0.1452 | 0.1454 | -0.2906 |
| Supervised d1 | 2111 | 4 | -0.1390 | 0.1465 | -0.2855 |
| Offline bandit | 2101 | 1 | -0.1413 | 0.1465 | -0.2878 |
| Offline bandit | 2107 | 1 | -0.1370 | 0.1469 | -0.2839 |
| Offline bandit | 2111 | 1 | -0.1489 | 0.1483 | -0.2972 |
| Preservation | 2101 | 1 | -0.1415 | 0.1471 | -0.2886 |
| Preservation | 2107 | 1 | -0.1391 | 0.1476 | -0.2867 |
| Preservation | 2111 | 1 | -0.1489 | 0.1496 | -0.2985 |
| Online bandit | 2101 | 64 steps | -0.1492 | 0.1437 | -0.2929 |
| Online bandit | 2107 | 64 steps | -0.1452 | 0.1469 | -0.2921 |
| Online bandit | 2111 | 64 steps | -0.1451 | 0.1533 | -0.2984 |

![Phase 24 · Does reinforcement improve the policy? · 1](figures/24-1.png)

Source: master notebook, cells 152–153 (one-based). [Date provenance](README.md#dates).
