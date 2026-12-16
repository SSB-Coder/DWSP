[All phases](README.md) · Milestone 2 · Phase 27

# How much confidence do we have?

The 95% paired bootstrap resamples 200 subjects together across policies 5,000 times and holds the decisions fixed. We average within subject across the three trained seeds first. Intervals reflect subject variation, with no multiplicity correction. Seed rows expose training variation separately. Skipped subjects contribute zero edit events. A resample can contain a different number of selected cases.

A fresh Qwen load reproduced **30 of 30** saved measurements exactly, including change statistics. As a separate implementation check, the optimized scoring batch differed from the earlier batching by at most 0.1250 log-probability units over five original CounterFact cases, with 0 preference changes across 50 margins. Each primary comparison used identical batching before and after its edit. Repeated measurements do not expand the test set.

| Outcome | Target | Observed | Status |
| --- | ---: | ---: | ---: |
| CounterFact strict / 100 | ≥ 40 | 14.0 | Missed |
| Harmful / 100 | ≤ 10 | 10.3 | Missed |
| zsRE strict / 50 | ≥ 15 | 0.0 | Missed |
| MMLU-Pro change | ≥ −1 pp | -1.43 pp | Missed |

The three edit targets use the mean across the selected training method’s seeds. The capability target uses the first seed only. The control comparisons and the small MMLU-Pro sample limit the conclusions.

*Historical record. Labels and evaluation panels can change between milestones.*
