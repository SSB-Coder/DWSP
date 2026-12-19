[All phases](README.md) · Milestone 8 · Phase 78

# When did the controllers choose to skip?

For each run we chose the score cutoff using the remaining 40 validation requests and 20 clean reversals. Each strict success earned 2 points. A harmful edit cost 1.35 points, a lost neighbor cost 0.255 and any edit cost 0.06. Ties favored fewer edits. The same cutoff was then applied to CounterFact and zsRE without test tuning.

The clean column shows how often the model edited validation reversals where the requested answer was already preferred. It is a diagnostic on cutoff selection. Compare models at the same number of edits in Phase 79.

*Historical record. Labels and evaluation panels can change between milestones.*
