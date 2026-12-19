[All phases](README.md) · Milestone 7 · Phase 67

# Which Qwen weights actually changed?

G used 22 of 24 layers. The learned controllers supplied the layer, channel scores and continuous parameters. The executor chose the highest-scoring groups of 192 input channels and constructed a rank-one change from Qwen3.5-2B-Base activations and gradients. The sparse path was restricted to down projections. The experiment did not give d1 unconstrained control of individual weights.

Proposal counts pool all seeds. Up counts up-projection edits. The last four columns average the selected edits. Scale is the requested update size, change L2 is the measured norm after rounding, and relative L2 compares that norm with the original matrix. Entries count weights that actually changed, in millions. Every trial used an isolated weight change followed by rollback.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | Proposals | Up | Layer 0 | Layers used | Scale | Change L2 | Relative L2 | Entries (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1200 | 0 | 220 | 12 | 0.986 | 0.987 | 3.4% | 3.48 |
| B | 1200 | 0 | 179 | 18 | 0.829 | 0.829 | 2.8% | 3.45 |
| C | 400 | 0 | 400 | 1 | 0.927 | 0.928 | 3.2% | 10.67 |
| D | 1200 | 0 | 212 | 23 | 0.965 | 0.966 | 3.3% | 3.49 |
| E | 1200 | 0 | 232 | 24 | 0.968 | 0.968 | 3.3% | 3.50 |
| F | 1200 | 0 | 196 | 22 | 0.992 | 0.992 | 3.4% | 3.04 |
| G | 1200 | 0 | 221 | 22 | 1.010 | 1.010 | 3.5% | 3.07 |
| H | 1200 | 0 | 237 | 21 | 0.829 | 0.829 | 2.9% | 3.14 |

![Phase 67 · Which Qwen weights actually changed? · 1](figures/67-1.png)

Source: master notebook, cells 283–284 (one-based). [Date provenance](README.md#dates).
