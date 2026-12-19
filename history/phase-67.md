[All phases](README.md) · Milestone 7 · Phase 67

# Which Qwen weights actually changed?

G used 22 of 24 layers. The learned controllers supplied the layer, channel scores and continuous parameters. The executor chose the highest-scoring groups of 192 input channels and constructed a rank-one change from Qwen3.5-2B-Base activations and gradients. The sparse path was restricted to down projections. The experiment did not give d1 unconstrained control of individual weights.

Proposal counts pool all seeds. Up counts up-projection edits. The last four columns average the selected edits. Scale is the requested update size, change L2 is the measured norm after rounding, and relative L2 compares that norm with the original matrix. Entries count weights that actually changed, in millions. Every trial used an isolated weight change followed by rollback.

*Historical record. Labels and evaluation panels can change between milestones.*
