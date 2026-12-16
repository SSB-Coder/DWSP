[All phases](README.md) · Milestone 3 · Phase 31

# Can d1 forecast a proposed edit?

E predicts outcomes from the d1 layer representation. F–H also take the proposed action as input. The model forecasts source and rephrase wins, any damage, fraction of neighbors lost and strict success. It refines continuous parameters twice by following its predicted utility, with no trial edit on Qwen. Discrete layers and matrices come from the model. We recorded the initial and revised controls of the chosen layer.

We used all 200 proposals per run for forecasting. The table averages AUROC and squared probability error (Brier score) across seeds. A value of 0.5 for AUROC indicates chance ranking. Lower Brier scores are better. G’s strict ranking AUROC reached 0.612, while the harm ranking remained at 0.548. On average it forecast 6.4% harm on forced edits and measured 18.2%. This underestimation matters when using the forecasts to decide whether to act. C produces no probabilities. The examples show the first selected strict success and harmful edit for G, seed 2101, where present. Positive hidden margins favor the requested answer.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | Strict AUC | Harm AUC | Strict Brier | Harm Brier | Pred. strict | Pred. harm | Actual strict | Actual harm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Original d1 | 0.357 | 0.568 | 0.119 | 0.159 | 17.0% | 19.9% | 12.3% | 19.3% |
| B · Old random head | 0.491 | 0.610 | 0.117 | 0.179 | 14.9% | 22.5% | 12.7% | 24.3% |
| D · Numerical | 0.536 | 0.650 | 0.112 | 0.161 | 9.8% | 20.2% | 12.5% | 22.2% |
| E · Richer request | 0.590 | 0.554 | 0.111 | 0.159 | 12.9% | 17.3% | 12.8% | 19.2% |
| F · Action forecast | 0.553 | 0.558 | 0.109 | 0.158 | 10.5% | 11.2% | 12.3% | 18.8% |
| G · d1 + feedback | 0.612 | 0.548 | 0.106 | 0.161 | 3.5% | 6.4% | 11.3% | 18.2% |
| H · Random + feedback | 0.641 | 0.676 | 0.126 | 0.210 | 8.9% | 8.1% | 14.3% | 25.8% |

| Subject | ID | Event | Matrix | Scale | Entries | Hidden margin | Lost | Pred. strict | Pred. harm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Last Call with Carson Daly | 1463 | Strict | 1 down | 0.561 | 7,658,249 | -1.31 → +0.19 | 0 | 5.1% | 5.0% |
| HNoMY Norge | 10682 | Harm | 3 down | 0.596 | 8,214,615 | -8.20 → -4.13 | 1 | 2.5% | 2.8% |

![Phase 31 · Can d1 forecast a proposed edit? · 1](figures/31-1.png)

Source: master notebook, cells 174–175 (one-based). [Date provenance](README.md#dates).
