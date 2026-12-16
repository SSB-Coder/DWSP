[All phases](README.md) · Milestone 3 · Phase 35

# Does the edit transfer beyond the scoring prompt?

zsRE uses the same policy scores, with 50 selected from 100 new questions. Strict requires all requested tokens correct on both wordings, newly correct on the hidden wording and preservation of previously correct locality tokens. Source, rephrase and locality are mean per-case token accuracies with the reference prefix supplied. Hidden first token is the accuracy before seeing any of the answer. B was the only version with a strict success at the matched budget. Its seed counts were 0, 2 and 1, covering two distinct subjects. G failed to make the first token correct on the selected hidden prompts. Even across all 100 forced proposals, G had zero strict successes.

For generation, seed 2101 was forced to edit 24 common CounterFact subjects and 20 single-edit MQuAKE-CF-3k-v2 cases. We greedily decoded up to 12 tokens. Answers must begin with the target at a word boundary, ignoring case and leading space. Multi-hop matches accept published aliases. Any of the three multi-hop prompts can qualify a case. G generated a matching answer on one hidden CounterFact rephrasing and no source prompt. On MQuAKE it matched two direct targets. No policy generated an accepted multi-hop answer on any of the 60 prompts.

We scored the d1 head on 3,270 BoolQ development examples using the shared frozen encoder. G answered 2,420 correctly, compared with 2,409 for the original head and 2,023 for H. H uses a randomized decision head and was never trained on BoolQ in this study. Its editing results and its ability to answer text questions are separate measurements. C and D bypass d1 and have no separate BoolQ score. MMLU-Pro used zero-shot answer-letter scoring on 70 fresh questions, five per category, repeated after each of three common isolated edits. We report distinct questions lost separately. These checks use the first seed. G scored 91 of 210 MMLU-Pro responses after editing, compared with 90 before. All three lost responses involved the same question. The net gain of one is too small to support a claim of improved general knowledge. The results are local evaluations on published datasets with custom splits and scoring rules. They cannot be read as official leaderboard scores.

A fresh Qwen load reproduced 48/48 exact checks of both scores and weight-change statistics. Replays assess repeatability on the same cases.

*Historical record. Labels and evaluation panels can change between milestones.*
