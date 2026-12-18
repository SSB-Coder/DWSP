[All phases](README.md) · Milestone 6 · Phase 61

# Can d1 predict the outcome?

On all proposals M estimated a 5.9% chance of damaging a neighboring fact on average. Actual damage occurred in 19.8%. The corresponding success predictions averaged 7.5% against 19.8% observed.

Forecasts were committed before testing. We scored all 400 proposals per run, including skipped ones. An AUROC of 0.5 is chance ranking. Lower Brier scores indicate better probability estimates. J through N add an outcome predictor and put extra weight on harm, strict success and trajectory loss. The controller makes two revisions using learned estimates. The forecast uses the parent controls and density, without seeing all 32 child scores.

Separately we measured 12 hidden interventions on each of 40 subjects, including group suppression, mixer suppression and restoration of the clean subject state. Impact rank compares the order of absolute effects within each subject. Change error compares predicted and observed signed log changes at depths 6, 12, 18 and 24 after an actual edit. Final rank compares depth 24 across subjects.

*Historical record. Labels and evaluation panels can change between milestones.*
