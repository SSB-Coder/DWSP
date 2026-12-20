[All phases](README.md) · Milestone 9 · Phase 86

# Evidence and limits

With 400 edits allowed per 800 requests, the pretrained-head policy F achieved 16.75 strict successes per 100 edits. The random-initialized, trained control G achieved 14.25. The paired difference was +2.50 points (95% interval -0.17 to +5.25). The interval includes zero. These data do not establish superiority or equivalence. Both policies used the pretrained d1-Omni encoder. F harmed at least one nearby preference in 20.67 per 100 edits, compared with 22.42 for G.

The three F minus G differences were 0.0, +1.0 and +6.5 points. Seed 2111 accounted for 26 of the 30 extra strict successes. A had the largest mean strict yield (19.75 per 100). E had the fewest harmful edits (18.50 per 100). These are descriptive findings.

The procedure produced temporary changes to real Qwen weights. The controller and a numerical executor jointly determined each edit. Of 100 forced generation cases, F achieved 0 new paired target prefixes with strict success. Its strict transfer count averaged 0.00 per 100 selected zsRE edits. These separate tests bound the claim we can make about useful answers. The experiment does not measure long-term retention, sequential editing, general intelligence, or an encoder-free control.

F's strict-success AUROC of 0.493 was near chance. Its strict yield was 16.75 per 100 selected edits and 17.58 per 100 forced proposals. This separates the ability to construct an effective update from the ability to predict which requests will work.

The controller ranks layers and predicts group scores, density, mixing and strength. A deterministic executor constructs a sparse rank-one update using the request and reference signals. The chart counts selected layers across all seeds. The table counts proposal layers across all 2,400 trials per arm and averages update size over the selected 1,200. Each intervention ended with rollback.

*Historical record. Labels and evaluation panels can change between milestones.*
