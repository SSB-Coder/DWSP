[All phases](README.md) · Milestone 4 · Phase 38

# Which parts of the computation matter?

We intervened at one layer per quarter of the network. We separately removed the strongest MLP channel group, suppressed the mixer at the prompt end, or restored a clean subject state after corrupting its embedding. H, I and J learned on 1,200 training interventions. We locked their predictions before measuring the 480 tests. The score ranks 12 absolute effects within each subject, averages across seeds and resamples 40 subjects. Constant vectors get zero correlation.

I’s mean correlation clears the 0.50 point target, but its interval extends below 0.50 and J has a higher point estimate. The separate post-edit forecast predicts the change in logit gap after an actual weight edit at depths 6, 12, 18 and 24. Error is mean absolute error after a signed log transform. Final change rank is the mean across seeds of rank correlation at depth 24.

*Historical record. Labels and evaluation panels can change between milestones.*
