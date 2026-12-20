[All phases](README.md) · Milestone 9 · Phase 84

# Matched editing methods

All eight methods were forced to edit the same 200 presampled requests. Controllers average three seeds. Fine-tuning uses six normalized gradient steps at layer 18. LoRA fits a rank-four update for six steps. The rank-one editor fits a residual at layer 18 with two local guards. The distributed variant shares that residual over layers 14, 16 and 18 and recomputes the keys. These last two are local adaptations inspired by ROME and MEMIT. They omit the original global covariance estimation and mass-edit solve.

The distributed adaptation produced more strict successes than F (33.5% versus 19.0%) and more harmful edits (53.0% versus 23.2%). The two gradient baselines favored the target on every source and rephrase while losing an initially correct neighbor on 197 of 200 subjects. Those results apply to these settings only.

Every comparison uses the identical 18-prompt scoring batch. The comparator fit times include thermal holds and exclude scoring. The distributed timing includes the shared residual fit. Update L2 combines the actual BF16 deltas across affected matrices. These methods have different optimization costs, supervision and support sizes.

*Historical record. Labels and evaluation panels can change between milestones.*
