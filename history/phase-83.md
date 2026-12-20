[All phases](README.md) · Milestone 9 · Phase 83

# Independent evaluation

With 400 edits allowed per 800 requests, the pretrained-head policy F achieved 16.75 strict successes per 100 edits. The random-initialized, trained control G achieved 14.25. The paired difference was +2.50 points (95% interval -0.17 to +5.25). The interval includes zero. These data do not establish superiority or equivalence. Both policies used the pretrained d1-Omni encoder. F harmed at least one nearby preference in 20.67 per 100 edits, compared with 22.42 for G.

**Strict success** requires a newly positive hidden paraphrase margin, a positive post-edit source margin and zero previously positive neighbors lost among eight. Harm means one or more losses. CF+ measures the preference on those neighbors with the edited statement prepended. It is reported separately.

**Batch check.** Cases 10840 and 11429 failed the individual source screen but favored the requested answer in the 18-prompt baseline batch. Both already favored the hidden rephrase there. Neither could count as a strict success. We retained both under the locked protocol.

**Uncertainty.** We average the three paired seed outcomes for each subject, keep skips unchanged, then resample 800 subjects together for 20,000 draws. The 95% percentile interval conditions on these seeds and fixed selections. Only F minus G strict success is confirmatory. Forced scores measure every proposal. The free cutoff is a separate policy that may abstain.

*Historical record. Labels and evaluation panels can change between milestones.*
