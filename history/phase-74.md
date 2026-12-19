[All phases](README.md) · Milestone 8 · Phase 74

# What changed when only edit strength varied?

We selected 160 training subjects from the earlier feedback panel without using test performance. For each subject we replayed a single sparse proposal from the first Milestone 7 seed, alternating between the two parent heads. Only its strength control changed, from −1.1 through 0 to +1.1. The actual update scale depends on the layer norm. Qwen’s original weights were restored after each trial.

Each strength has 160 observations. Strict success requires the requested answer to beat the original on the source and a newly corrected rephrase with no lost preferences among eight neighboring facts. The prefix columns count actual 12-token greedy completions starting with the target. Two of those eight neighbors were also generated. The training records preserve prompts, completions, exact controls, weight changes, before-and-after scores and internal gaps at four layers.

Going from middle to high increased source prefix matches from 18 to 31. Strict successes stayed at 20 and harmful edits rose from 59 to 70. These paired examples were used only in training.

*Historical record. Labels and evaluation panels can change between milestones.*
