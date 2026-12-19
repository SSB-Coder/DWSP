[All phases](README.md) · Milestone 8 · Phase 77

# What changed inside Qwen?

The 24 Qwen layers each have 32 channel groups. The learned controls determine the layer, select 4–16 groups of 192 inputs each and set the magnitude and mixing coefficients. A fixed executor constructs the rank-one update from activations and gradients and writes it to a down projection. Every edit was reversed. This design still constrains the matrices and update family available to d1.

Proposal counts pool all three seeds. Up counts up-projection edits. Scale, measured L2 change, change relative to the original matrix and changed entries in millions are averages over selected edits. Revised layer is the fraction of selections that switched layer during revision. Score gain measures change before calibration.

On a 40-subject subset of the held-out panel, 12 hidden interventions per subject measured the effect of disturbing internal activations. Effect rank is the mean within-subject Spearman correlation with absolute measured effects, with a subject bootstrap interval. We also measured changes to the target versus foil gap at layers 5, 11, 17 and 23. Errors use signed log-transformed changes. Final rank compares predictions with actual changes at layer 23.

*Historical record. Labels and evaluation panels can change between milestones.*
