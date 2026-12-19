[All phases](README.md) · Milestone 7 · Phase 69

# What did the controllers learn during training?

The frozen request encoder supplied context. We adapted each base head for eight supervised epochs and collected paired feedback from real Qwen edits on the same 256 training requests per seed. M starts from d1’s pretrained head, N from random initialization. Drift is the L2 change in the tracked head parameters. The counts below describe training feedback, which was separate from the test subjects.

Each outcome model learned from 768 earlier sparse trials on 128 training requests and 512 feedback trials per seed. It combined the hidden state and original forecasts with 14 controls, 32 group scores, the selected groups and their activation features. D and F share a model. E and G share another that also ranks better edits above worse ones for the same request. H uses this second objective with N. Compare loss within each objective.

*Historical record. Labels and evaluation panels can change between milestones.*
