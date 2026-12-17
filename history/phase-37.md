[All phases](README.md) · Milestone 4 · Phase 37

# Predicting the first token from a partial trace

Given the subject and relation marker and the two prompt slots through the indicated depth, the controller predicts which of two first tokens Qwen favors at the final layer. We zero all 52 older features and generated positions. Traces come from a causal replay. The deepest partial trace ends one layer early.

Only 4 of 200 favor the requested token. There were three positives among 400 training subjects. We taught both candidate orders. At test we exchange candidate logits and negate their differences for 100 randomly chosen subjects, then flip those labels. E has no candidate logits. Check original-order AUROC and the majority accuracy of 98.0% to judge whether predictions distinguish cases. A tie counts toward the old token. The intermediate Qwen logit gap alone achieves 0.978 balanced AUROC at 23 layers. This exploratory comparison helps explain why the late prediction task can be easy.

*Historical record. Labels and evaluation panels can change between milestones.*
