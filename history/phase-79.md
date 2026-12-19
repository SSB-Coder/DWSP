[All phases](README.md) · Milestone 8 · Phase 79

# Seven controllers at equal coverage

For each run we selected the highest-ranked 200 of 400 CounterFact and 100 of 200 zsRE requests. Subjects were screened for source failure. Three training seeds were paired across controllers. A, C and D differ only in request ranking. Their identical edits were measured once per seed and checked again in the independent replay. The evaluation therefore covers 12,600 policy outcomes from 9,000 distinct policy-by-case executions, before any replay.

For CounterFact we compare mean answer log probabilities. Harm is the loss of one or more previously correct neighbor preferences. Lost counts the individual preferences. CF+ records eight additional contextual prompts. On zsRE, source and rephrase must both be fully correct under teacher forcing, with a newly complete rephrase and no lost locality tokens. The first token is measured on the rephrase. Skipped cases retain baseline scores.

Only F versus G on strict CounterFact success was the primary comparison. The 95% intervals use 5,000 paired subject resamples after averaging over seeds, conditional on the fitted policies and locked selection decisions. They do not capture all training variation. Other contrasts are exploratory and unadjusted for multiplicity.

*Historical record. Labels and evaluation panels can change between milestones.*
