[All phases](README.md) · Milestone 4 · Phase 38

# Which parts of the computation matter?

We intervened at one layer per quarter of the network. We separately removed the strongest MLP channel group, suppressed the mixer at the prompt end, or restored a clean subject state after corrupting its embedding. H, I and J learned on 1,200 training interventions. We locked their predictions before measuring the 480 tests. The score ranks 12 absolute effects within each subject, averages across seeds and resamples 40 subjects. Constant vectors get zero correlation.

I’s mean correlation clears the 0.50 point target, but its interval extends below 0.50 and J has a higher point estimate. The separate post-edit forecast predicts the change in logit gap after an actual weight edit at depths 6, 12, 18 and 24. Error is mean absolute error after a signed log transform. Final change rank is the mean across seeds of rank correlation at depth 24.

*Historical record. Labels and evaluation panels can change between milestones.*

| Controller | Impact rank [95%] | Post-edit error | Zero-change error | Final change rank |
| --- | ---: | ---: | ---: | ---: |
| H · Interventions | 0.536 [0.454, 0.615] | 0.615 | 1.029 | 0.337 |
| I · d1 + feedback | 0.537 [0.454, 0.616] | 0.602 | 0.969 | 0.357 |
| J · Random + feedback | 0.582 [0.508, 0.652] | 0.558 | 0.968 | 0.661 |

![Phase 38 · Which parts of the computation matter? · 1](figures/38-1.png)

Source: master notebook, cells 196–197 (one-based). [Date provenance](README.md#dates).
