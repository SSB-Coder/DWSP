[All phases](README.md) · Milestone 8 · Phase 81

# Did other abilities survive the edit?

The MQuAKE sample contains 50 single-rewrite cases. First measures direct rewrite prefix matches. Any counts subjects with at least one accepted multi-hop prefix. Total counts correct multi-hop prefixes among 150 questions. Every selected strict zsRE success was independently replayed and tested with free generation on the source, rephrase and locality prompt.

On MMLU-Pro we used next-letter scoring for ten fresh questions in each of 14 categories. Three separate edits were applied to Qwen, each tested against the same 140 questions. The unedited model scored 50/140. Lost and gained show correctness flips across 420 paired observations. The individual columns use CounterFact case IDs. The baseline scored 50/140 on the first evaluation and was checked again after rollback of each block. A, C and D share the same patch and therefore the same forced responses. BoolQ measures the original and two adapted d1 heads on all 3,270 validation examples. Controllers sharing a head share its score. These are study-specific retention tests, not official leaderboard evaluations.

*Historical record. Labels and evaluation panels can change between milestones.*
