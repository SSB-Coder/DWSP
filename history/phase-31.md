[All phases](README.md) · Milestone 3 · Phase 31

# Can d1 forecast a proposed edit?

E predicts outcomes from the d1 layer representation. F–H also take the proposed action as input. The model forecasts source and rephrase wins, any damage, fraction of neighbors lost and strict success. It refines continuous parameters twice by following its predicted utility, with no trial edit on Qwen. Discrete layers and matrices come from the model. We recorded the initial and revised controls of the chosen layer.

We used all 200 proposals per run for forecasting. The table averages AUROC and squared probability error (Brier score) across seeds. A value of 0.5 for AUROC indicates chance ranking. Lower Brier scores are better. G’s strict ranking AUROC reached 0.612, while the harm ranking remained at 0.548. On average it forecast 6.4% harm on forced edits and measured 18.2%. This underestimation matters when using the forecasts to decide whether to act. C produces no probabilities. The examples show the first selected strict success and harmful edit for G, seed 2101, where present. Positive hidden margins favor the requested answer.

*Historical record. Labels and evaluation panels can change between milestones.*
