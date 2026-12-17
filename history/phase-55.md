[All phases](README.md) · Milestone 5 · Phase 55

# When should the controller abstain?

The threshold maximizes validation reward on 80 edit requests and 20 already-correct reversals of validation facts. Reward adds two for strict success, subtracts 1.35 for harm, 0.255 per lost neighbor and 0.06 per edit. The clean counts are in-sample. K accepted just 3.3 of 200 requests on average. The lower damage count at that threshold came with almost no coverage. The last table shows the largest ranked prefix with at most ten harmful edits on the test data. That retrospective cutoff is unavailable at deployment.

*Historical record. Labels and evaluation panels can change between milestones.*
