[All phases](README.md) · Milestone 6 · Phase 59

# What changed with query-specific graphs?

We recorded 650 fresh traces. First-token replay without a cache agreed with cached generation on 644 cases. We kept all discrepancies. Mean relative trace quantization error was 2.0%. This check is separate from the edit reload checks.

The dynamic graph uses 32 groups per layer, or 768 nodes. Each group uses four unedited measurements of source, subject, reference energy and signed overlap. Its four nearest groups in the next layer replace the previous uniform structural messages. The five other graph relations stay fixed. I, M and N receive this graph. The controller still ranks layers. Sparse variants also score individual groups.

All controls use the same 50 forced requests per seed. The 384-node control pools adjacent pairs. Permutation shuffles the dynamic destinations. Off removes all messages. BeforeM and beforeN precede feedback. The reference for differences and layer switches is M, except for beforeN which is compared with N. Intervals resample the same subjects 5,000 times. These controls change inference inputs without retraining.

*Historical record. Labels and evaluation panels can change between milestones.*
