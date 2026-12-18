[All phases](README.md) · Milestone 6 · Phase 65

# Do edits transfer and preserve other skills?

M achieved 0.0 strict zsRE successes per 100 selected edits. On the 50 generated CounterFact paraphrases it had 2 answer hits. On MQuAKE it had 0 hits across 150 follow-up questions. These tests use first-seed generations on shared subjects. They measure something different from ranking the requested answer over one alternative.

Each version selects 100 of 200 fresh zsRE questions. A strict success requires complete teacher-forced source and newly complete hidden rephrase tokens, preserving previously correct locality tokens. The first answer is the target. On 20 audited questions the three batched scores agreed with individual scores on 20 cases and the source agreed with an independent token check on 20. Of 40 unedited raw responses, 39 began with a newline. Immediate token accuracy is sensitive to that formatting.

The direct rank-one version L was the only controller with selected strict zsRE successes. All three came from seed 2111 and layer 19. They averaged one success per 100 across the three seeds. A post-hoc check reloaded those three edits and generated source and rephrase responses one at a time. Both responses began with the requested answer in 3 of the three cases. All three edits replayed exactly, but the answer was repeated until the 12-token limit on both wordings in every case. These are token-level hits with repetitive output. This check was selected after seeing the scores. It cannot estimate overall performance. Full outputs

The prespecified CounterFact and MQuAKE generation checks and extra zsRE format checks use up to 12 tokens at seed 2101. An answer must start with the requested text or accepted alias after whitespace. The extra QA format check uses the same 20 zsRE subjects. MQuAKE has one requested rewrite per case and three follow-ups. MMLU-Pro repeats 140 fresh questions across three independent edits and counts 420 responses. BoolQ checks the decision heads on all 3,270 reused validation items. C bypasses d1. We reproduced 84 of 84 sampled edits exactly after reloading Qwen.

These are study-specific evaluations on filtered benchmark samples, with full BoolQ validation. They are separate from official leaderboard scores.

*Historical record. Labels and evaluation panels can change between milestones.*
