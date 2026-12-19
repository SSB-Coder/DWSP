[All phases](README.md) · Milestone 7 · Phase 73

# Do the changes carry over to generated answers?

The first seed was tested with forced edits on 50 CounterFact and 50 MQuAKE requests. We checked whether the first 12 generated tokens began with an accepted answer, ignoring case. MQuAKE uses only the first rewrite. First measures that rewrite. Any counts subjects with at least one multi-hop hit, and total counts hits across 150 questions. Prefix matches can include degenerate text.

On these 50 CounterFact requests, G passed the strict preference check 12 times. In only 1 of those cases, both generated answers also began with the target. Case 21770 shows a successful switch to the requested counterfactual Toyota. In case 20651 the pairwise test passed, yet the generated rephrase began with the United States instead of India. Case 9359 lost two nearby facts. Targets here are requested substitutions, not claims about the real world.

MMLU-Pro used next-letter scoring on ten new questions in each of 14 categories. Three separate CounterFact edits were each tested on the same 140 questions. The original answered 48 of 140 correctly. The table shows correct answers across 420 paired observations, losses, gains and the percentage point change. The column headings in the next table are CounterFact case IDs. These sampled retention checks use a different protocol from official leaderboard evaluations.

BoolQ covered all 3,270 validation examples using the original d1 head and the two adapted heads. Versions sharing a head share its result. C bypasses d1. This measures the decision model separately from edited Qwen. Across all versions and seeds, H2101 had the sole selected strict zsRE success. The replay reproduced both target prefixes. Unedited Qwen already named Nintendo in both completions. The edit moved Nintendo to the beginning. This change in wording gives no evidence that Qwen learned a new fact.

*Historical record. Labels and evaluation panels can change between milestones.*
