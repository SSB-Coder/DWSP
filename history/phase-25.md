[All phases](README.md) · Milestone 2 · Phase 25

# Does the change transfer?

zsRE reserves a hidden rephrase and a locality question. A strict success requires exact teacher-forced target tokens on both wordings, a newly correct rephrasing and preservation of all previously correct locality tokens. The last three percentages include skips. We reused the source question when there was no practice paraphrase.

Every policy skipped all 100 zsRE questions under its validation cutoff. At 50 forced edits per policy, **no target’s first token became the top prediction on either wording**. Later tokens sometimes improved when the correct preceding tokens were supplied. This explains the positive token averages alongside zero strict successes. In the separate 24-case CounterFact generation sample, the requested answer never appeared as the first words on either wording, before or after editing.

We tested the first 24 selected CounterFact subjects in test order. We also ran **native2101** on 20 single-edit MQuAKE-CF-3k-v2 cases. Direct target matches rose from 0 to 4 of 20, with zero accepted multi-hop completions across 60 prompts. For MQuAKE we tested the direct target and three published multi-hop questions per case. A match requires the generated text to begin with a target or accepted alias, ignoring case and leading whitespace, at a word boundary. Generation used up to eight direct tokens and ten multi-hop tokens.

On the 3,270 labeled BoolQ development items, adapting d1’s text head changed 11 answers. Five became correct and six became wrong, for a net loss of one. The Qwen capability check uses zero-shot answer-letter scoring on 70 previously unused MMLU-Pro questions, five per category, repeated after three isolated edits. These are local evaluations on published datasets. The small transfer panels cannot establish broad competence.

*Historical record. Labels and evaluation panels can change between milestones.*
