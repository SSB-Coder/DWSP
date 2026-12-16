[All phases](README.md) · Milestone 2 · Phase 22

# Can the controller predict consequences?

The controller predicts five outcomes before editing. One temperature per checkpoint selected on validation cases rescales the logits. These predictions share the d1 representation with the layer ranker. Severity is the number of previously correct answers lost divided by eight.

We evaluated all 200 first-choice proposals of **native2101**, including cases it would skip. The strict-success AUROC was **0.441** and the damage AUROC was **0.566**. A value of 0.5 is chance ranking. The score ranked hidden-wording wins more reliably than strict success. It overpredicted the frequency of harm and underpredicted strict successes. The forecast targets were learned from randomized training actions. The generated action can differ from those trials.

*Historical record. Labels and evaluation panels can change between milestones.*

| Target | Observed | Forecast | AUROC | Mean sq. error | Mean abs. error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original win | 37.5% | 30.1% | 0.679 | 0.2198 | 0.419 |
| Hidden win | 31.5% | 17.8% | 0.703 | 0.2169 | 0.357 |
| Any harm | 10.5% | 20.2% | 0.566 | 0.1085 | 0.259 |
| Loss fraction | 1.4% | 6.5% | — | 0.0051 | 0.064 |
| Strict success | 18.0% | 10.3% | 0.441 | 0.1564 | 0.248 |

![Phase 22 · Can the controller predict consequences? · 1](figures/22-1.png)

Source: master notebook, cells 148–149 (one-based). [Date provenance](README.md#dates).
