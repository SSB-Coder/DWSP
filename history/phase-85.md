[All phases](README.md) · Milestone 9 · Phase 85

# Reproducibility and transfer

The standard scorer reran 16 CounterFact and four zsRE subjects after a fresh load, across all 12 controller and seed combinations. We compared original scores, changed weights as measured by the saved delta summaries, edited scores and rollback. The evidence verifies sampled replay and offline analysis. Separately, the final table compares rebuilding the M8 recipes on the same 100 validation inputs before calibration. These training runs are not bitwise reproducible. Small numerical discrepancies in the first epoch and later differences in online feedback prevent treating a retrained controller as a saved checkpoint.

**Answer checks.** Greedy generation allows 12 new tokens. Prefix checks ignore case and require a word boundary. New joint means strict success plus both target prefixes together for the first time. The generated neighbor loss count spans 200 prompts. zsRE uses teacher-forced exact tokens for the source and previously incomplete rephrase with no lost correct locality tokens. The multi-hop test counts accepted answer prefixes on MQuAKE. These are local metrics on real datasets.

**Inspect the answer.** In case 15090, A and E changed layer 23. The source completion switched from “Adobe Systems, Inc.” to twelve repetitions of “Sega.” Both passed the prefix check. In case 4795, F changed layer 22. It generated the requested prefix on both prompts, but the hidden margin tied at zero and it lost one neighbor. No policy produced a multi-hop target on this MQuAKE subset.

**Retention checks.** MMLU-Pro repeats 140 questions under three separate edits per policy. BoolQ uses all validation items on the original and two adapted d1 heads shared across arms. These repeated observations cannot be treated as independent trials.

*Historical record. Labels and evaluation panels can change between milestones.*
