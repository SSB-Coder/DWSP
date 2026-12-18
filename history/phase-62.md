[All phases](README.md) · Milestone 6 · Phase 62

# Which weights did each controller change?

On these same subjects M changed 3.44 million entries per selected edit compared with 7.54 million for the previous graph model B. Sparsity did not ensure fewer neighbor losses. M and N each made 46 strict changes per 200 requests on average, with different rankings. Selecting requests with N and applying M’s changes gave 25.5 successes per 100 retrospectively. This exploratory combination requires a new test set before drawing conclusions.

Each proposed change was applied to a live Qwen matrix in memory. M, N and K choose a layer, continuous strength and group scores. A fixed executor selects a density-controlled subset of 32 groups and uses Qwen gradients and reference activations. L constructs a rank-one update using coefficients over activations and requested and old token output embeddings. Its input features still include gradient information. The other versions use earlier gradient-based updates. None searches hidden test outcomes to choose an edit.

Layer counts cover all proposals. Norms and changed entries cover selected edits after BF16 rounding. Swapping which version selects the subjects and which supplies the edit reuses measured outcomes, averaged across seeds per 100 selected requests.

*Historical record. Labels and evaluation panels can change between milestones.*
