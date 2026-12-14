[All phases](README.md) · Milestone 1 · Phase 14

# Damage prediction

**Learning to anticipate losses**

Training used 80 subjects and validation used 12. The test comprised 48 new subjects and 288 proposals. The side-effect score separated damaging from harmless proposals with AUROC 0.674. Its benefit score was near chance at 0.499.

At 24 edits per system, strict successes moved from 5 to 6 and individual losses fell from 44 to 31. Both estimates were imprecise. With its own cutoff, the new policy chose 19 edits and achieved four strict successes.

*Historical record. Labels and evaluation panels can change between milestones.*
