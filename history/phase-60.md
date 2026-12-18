[All phases](README.md) · Milestone 6 · Phase 60

# What happened in controlled training edits?

On training subjects the low-dose sparse edit in early layers achieved 17 strict successes, with 18 harmful edits. A higher dose produced 22 successes and 41 harmful edits. Direct high-dose changes in later layers produced zero strict successes and harmed 118 of 128 requests.

We reused 5,196 historical development trials, including clean cases, and 1,200 intervention labels. Each new supervised controller trains on the common data. Sparse and direct versions also receive 768 measured examples of their own update family. For each of 128 training subjects we sampled one early and one later layer. We varied dose, reversed group preferences for sparse updates or reversed input coefficients for direct updates. All 1,536 new interventions were restored separately. The edits here are training data.

*Historical record. Labels and evaluation panels can change between milestones.*
