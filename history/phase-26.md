[All phases](README.md) · Milestone 2 · Phase 26

# How do other editors compare?

All editors received the same 24 randomly selected CounterFact subjects. We forced one action for each subject, including those a controller would normally skip. Each comparison starts from the original weights. The published approaches differ in their fitting cost and training needs.

Direct SGD updates layer 18 in six steps. Rank-four LoRA trains two factors for six steps. The other four comparisons are **local adaptations**. The fitted rank-one editor uses a regularized key and an optimized value. The distributed editor shares that value across layers 14, 16 and 18 and refreshes the keys. The null-space editor projects away the two visible reference keys. The learned map transforms gradient factors with a small residual network trained on 48 earlier subjects.

The distributed editor had the most strict successes, 8 of 24, and 13 harmful edits. The selected d1 checkpoint had 4 strict successes and 4 harmful edits. Direct SGD, LoRA and the learned gradient map each won on both target wordings for all 24 subjects and damaged neighbors on every subject. This illustrates why the strict test includes preservation. We did not optimize the baselines on test cases. Their learning rates, layer choices and update norms could strongly affect this comparison.

These adaptations examine principles from ROME, MEMIT, AlphaEdit and MEND. We used local reference statistics and training on this Qwen checkpoint. The numbers cannot be attributed to the authors’ full implementations.

*Historical record. Labels and evaluation panels can change between milestones.*
