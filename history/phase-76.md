[All phases](README.md) · Milestone 8 · Phase 76

# Did recalibration fix overconfidence?

The first 40 validation subjects fitted a separate regularized logistic correction for each applicable policy and seed. C recalibrates strict success. D recalibrates harm and the expected fraction of neighbors lost. E, F and G recalibrate all three. Corrections adjust rankings after proposal generation. They cannot repair an individual weight change. A, C and D therefore have identical outcomes when every edit is forced.

The first table compares predicted and observed frequencies on all 400 CounterFact proposals per seed. AUROC measures ranking, with 0.5 indicating chance. A smaller Brier score indicates less squared probability error. A monotone calibration can reduce error while leaving AUROC unchanged.

Uncertainty here is a proxy based on predicted Bernoulli variance. It is twice the sum of the strict and harm variances. E, F and G subtract 0.12 times this value from their score. Each quartile contains 100 cases per seed. An overconfident model can still assign a low uncertainty score to a poor edit.

*Historical record. Labels and evaluation panels can change between milestones.*
