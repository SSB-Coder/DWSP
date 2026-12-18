[All phases](README.md) · Milestone 6 · Phase 64

# Fourteen versions at equal coverage

Per 100 selected CounterFact edits, the combined d1 system averaged 23.0 strict successes and 24.2 harmful edits. The matched random head averaged 23.0 and 24.5. The paired success difference was 0.0 [-4.8, +4.8] with a 95% interval. On these subjects the paired success difference for M compared with the older graph system B was +3.8 [-0.5, +8.2] per 100. The interval includes zero. Fixed layer zero lost fewer neighboring answers than M.

Strict success requires preference for the requested answer on the original prompt and a newly successful hidden paraphrase, without losing any previously correct answer on eight hidden neighboring facts. Harm means losing at least one. Lost counts individual losses. Source, rephrase, nearby and CounterFact+ rates cover all 400 subjects, retaining original scores on skipped requests. CounterFact+ adds eight prefixed neighbor prompts per request.

The primary comparison is M against N, using the same pretrained request encoder and matched adaptation. Intervals resample subjects after averaging seeds. No test-based parameter selection was allowed. Dashed lines show registered targets. The other 12 versions and alternative comparisons are exploratory.

*Historical record. Labels and evaluation panels can change between milestones.*
