[All phases](README.md) · Milestone 3 · Phase 32

# Learning from successful and harmful actions

E and F used a pretrained d1 decision head. We trained an otherwise matched randomly initialized head as the starting point for H. Each used the same three seeds, 12 epochs, randomly ordered minibatches, a preference loss, outcome prediction and imitation of successful controls. We oversampled repeated interventions. The inaction alternative was included during preference training. A decreasing training loss alone cannot establish generalization.

We scored each policy’s actual proposal on 32 development requests and 12 clean controls. Six validation subjects occur with both request directions, so these 44 observations cover 38 subjects. The validation cutoff maximized two points per strict success, minus one per harmful edit, 0.18 per lost neighbor and 0.06 per action. Ties favored fewer actions. The tags combine the version letter and seed. Kept includes the clean controls. The fixed-budget test below uses the ordering of test scores independently of this cutoff.

*Historical record. Labels and evaluation panels can change between milestones.*
