[All phases](README.md) · Milestone 6 · Phase 62

# Which weights did each controller change?

On these same subjects M changed 3.44 million entries per selected edit compared with 7.54 million for the previous graph model B. Sparsity did not ensure fewer neighbor losses. M and N each made 46 strict changes per 200 requests on average, with different rankings. Selecting requests with N and applying M’s changes gave 25.5 successes per 100 retrospectively. This exploratory combination requires a new test set before drawing conclusions.

Each proposed change was applied to a live Qwen matrix in memory. M, N and K choose a layer, continuous strength and group scores. A fixed executor selects a density-controlled subset of 32 groups and uses Qwen gradients and reference activations. L constructs a rank-one update using coefficients over activations and requested and old token output embeddings. Its input features still include gradient information. The other versions use earlier gradient-based updates. None searches hidden test outcomes to choose an edit.

Layer counts cover all proposals. Norms and changed entries cover selected edits after BF16 rounding. Swapping which version selects the subjects and which supplies the edit reuses measured outcomes, averaged across seeds per 100 selected requests.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | Proposals | Up | Layer 0 | Layers used | Δ L2 | Entries (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M4 activations | 1200 | 3 | 272 | 7 | 1.052 | 7.11 |
| B · M5 graph d1 | 1200 | 3 | 353 | 12 | 1.102 | 7.54 |
| C · Fixed layer zero | 400 | 0 | 400 | 1 | 0.928 | 10.66 |
| D · M5 graph random | 1200 | 1 | 444 | 8 | 1.106 | 7.33 |
| E · Expanded d1 | 1200 | 0 | 167 | 12 | 0.976 | 7.67 |
| F · Expanded random | 1200 | 3 | 243 | 16 | 0.929 | 7.56 |
| G · Full d1 head | 1200 | 0 | 139 | 13 | 0.992 | 7.80 |
| H · Full random head | 1200 | 17 | 227 | 19 | 0.945 | 7.87 |
| I · Dynamic graph | 1200 | 0 | 149 | 11 | 0.955 | 7.56 |
| J · Outcome prediction | 1200 | 0 | 148 | 15 | 0.950 | 8.22 |
| K · Sparse groups | 1200 | 0 | 137 | 16 | 1.014 | 3.49 |
| L · Direct rank one | 1200 | 0 | 103 | 18 | 0.985 | 9.89 |
| M · Combined d1 | 1200 | 0 | 208 | 15 | 0.942 | 3.44 |
| N · Combined random | 1200 | 0 | 290 | 21 | 0.868 | 3.45 |

| Select | Construct | Strict / 100 | Harmful | Lost |
| --- | ---: | ---: | ---: | ---: |
| A | M | 22.3 | 22.5 | 39.0 |
| A | N | 20.2 | 19.2 | 32.8 |
| B | M | 19.3 | 19.5 | 36.2 |
| B | N | 17.7 | 16.3 | 29.7 |
| C | M | 22.3 | 24.2 | 44.2 |
| C | N | 22.0 | 21.2 | 37.8 |
| M | M | 23.0 | 24.2 | 44.2 |
| M | N | 19.8 | 16.8 | 28.7 |
| N | M | 25.5 | 23.0 | 40.3 |
| N | N | 23.0 | 24.5 | 45.0 |

### First selected success and first harmful edit for M at seed 2101

| Case | Subject | Requested | Outcome | Layer | Scale | Changed entries | Source margin | Hidden margin | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20997 | Alfa Romeo Alfasud | Fiat → BMW | Strict | 4 | 0.806 | 3,590,086 | -3.38 → +1.50 | -0.16 → +0.84 | 0 |
| 10953 | Clement IX | pope → cardinal | Harm | 2 | 0.756 | 3,543,598 | -2.88 → +5.25 | -3.06 → +0.44 | 5 |

![Phase 62 · Which weights did each controller change? · 1](figures/62-1.png)

Source: master notebook, cells 260–261 (one-based). [Date provenance](README.md#dates).
