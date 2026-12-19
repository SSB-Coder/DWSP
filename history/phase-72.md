[All phases](README.md) · Milestone 7 · Phase 72

# Eight versions at equal coverage

We selected the highest-ranked 200 of 400 CounterFact requests and 100 of 200 zsRE requests per run. Both panels screened for initial source failures. Each version used seeds 2101, 2107 and 2111 except deterministic C. These are study-specific benchmark subsets. The first table reports outcomes per 100 selected. Subsequent tables include skips at their original scores.

The CounterFact score compares mean log probabilities for two target strings. A strict CounterFact success requires both prompts to favor the new target, a newly corrected hidden rephrase and zero losses among eight nearby facts. Harm means at least one previously correct neighbor was lost. CF+ measures eight contextual variants separately. On zsRE, strict success requires all source and rephrase tokens correct under teacher forcing, a newly complete rephrase and no lost locality tokens. First token refers to the hidden rephrase.

The paired 95% intervals use 5,000 resamples of subjects after averaging across seeds. Each subject keeps its locked selection status under both policies. This covers subject variation conditional on these fitted policies. Only G versus H was primary. The exploratory comparisons have no adjustment for multiple testing.

*Historical record. Labels and evaluation panels can change between milestones.*
