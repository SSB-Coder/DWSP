[All phases](README.md) · Milestone 2 · Phase 22

# Can the controller predict consequences?

The controller predicts five outcomes before editing. One temperature per checkpoint selected on validation cases rescales the logits. These predictions share the d1 representation with the layer ranker. Severity is the number of previously correct answers lost divided by eight.

We evaluated all 200 first-choice proposals of **native2101**, including cases it would skip. The strict-success AUROC was **0.441** and the damage AUROC was **0.566**. A value of 0.5 is chance ranking. The score ranked hidden-wording wins more reliably than strict success. It overpredicted the frequency of harm and underpredicted strict successes. The forecast targets were learned from randomized training actions. The generated action can differ from those trials.

*Historical record. Labels and evaluation panels can change between milestones.*
