[All phases](README.md) · Milestone 9 · Phase 82

# Locked design and power

**One confirmatory question.** Does initializing the decision head from d1-Omni improve the number of strict successes per 100 selected CounterFact edits? The 600M request encoder is pretrained in both arms. A reconstructs the earlier policy, E adds strength training and calibration, F adds answer supervision, and G repeats F with a trained random-initialized head.

**Power before testing.** The prior 400 subjects gave a paired standard deviation of 41.55 points after scaling to 100 selected edits. The normal approximation for a two-sided 5% test and 80% power gives 543 subjects for five points, or 4.12 points at 800. This planning calculation assumes similar dispersion. A small effect can remain unresolved.

**Separation.** The training data include 400 earlier subjects and 20 reversed examples. Three-strength training reuses 480 measured edits on 160 training requests. Feedback runs anew for M and N. Forty validation subjects calibrate risks. A further 40 plus 20 reversed examples set optional score cutoffs. The 800 CounterFact subjects pass eligibility filters including initial rewrite failure. Ranks were locked before test edits. Sampling excludes known subject strings, not every alias or related entity.

*Historical record. Labels and evaluation panels can change between milestones.*
