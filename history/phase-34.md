[All phases](README.md) · Milestone 3 · Phase 34

# Which controller edited most reliably?

Every controller proposed an edit for the same 200 new CounterFact subjects. The original model won on 0.0% of source prompts, 12.0% of hidden rephrases, 87.3% of neighbors and 60.6% of prefixed neighbors. In the scatterplots each point represents a subject and seed. Values above the diagonal moved toward the requested answer. Winning the rephrase alone does not qualify as strict. We froze all actions before validation, then locked the cutoffs before the test measurements. No hidden benchmark answers or post-edit probes were used for test decisions. All subjects were evaluated in isolation. The three tables report 100 selected edits, 200 forced edits and the validation cutoff. Rates include skipped subjects at their original values.

Strict success requires a win over the old completion on the source, a newly won hidden rephrasing and no previously correct hidden neighbor lost. Harmful means at least one such loss. Lost counts individual answers. Each subject has eight hidden neighbors and eight CounterFact+ prompts prefixed with the requested fact. These preference tests compare mean log probability per token. Batching the CounterFact+ and ordinary prompts together changed the original margins by up to 0.1875 log-probability units on the four diagnostic cases, with no change to which completion won in 40 comparisons. Each edit was scored against the same batching before and after.

The 320 fresh test names across CounterFact, zsRE and MQuAKE had no matches among 1,640 historical names after normalizing case and whitespace. Aliases may still overlap. We screened CounterFact for compatible token boundaries and a losing source answer. We screened zsRE for an incorrect source completion. The resulting panels are conditional samples.

The primary comparison is G minus H. Forcing both to edit all 200 subjects gave **-6.0 [-11.3, -0.7]** as the difference in strict successes per 200. Paired intervals use 5,000 subject resamples holding decisions fixed after averaging over seeds. They describe subject variation. No multiple-comparison correction was applied to secondary contrasts. A, B and D retain their earlier trained checkpoints. C is deterministic with a neutral layer-0 update and ranks cases by the original source margin.

*Historical record. Labels and evaluation panels can change between milestones.*
