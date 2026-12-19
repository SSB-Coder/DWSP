[All phases](README.md) · Milestone 7 · Phase 69

# What did the controllers learn during training?

The frozen request encoder supplied context. We adapted each base head for eight supervised epochs and collected paired feedback from real Qwen edits on the same 256 training requests per seed. M starts from d1’s pretrained head, N from random initialization. Drift is the L2 change in the tracked head parameters. The counts below describe training feedback, which was separate from the test subjects.

Each outcome model learned from 768 earlier sparse trials on 128 training requests and 512 feedback trials per seed. It combined the hidden state and original forecasts with 14 controls, 32 group scores, the selected groups and their activation features. D and F share a model. E and G share another that also ranks better edits above worse ones for the same request. H uses this second objective with N. Compare loss within each objective.

*Historical record. Labels and evaluation panels can change between milestones.*

| Head | Seed | Drift | Feedback trials | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M | 2101 | 5.848 | 256 | 31 | 75 | 120 |
| M | 2107 | 5.346 | 256 | 36 | 80 | 157 |
| M | 2111 | 5.774 | 256 | 38 | 73 | 102 |
| N | 2101 | 6.114 | 256 | 51 | 77 | 151 |
| N | 2107 | 6.173 | 256 | 35 | 82 | 178 |
| N | 2111 | 6.117 | 256 | 35 | 63 | 108 |

| Outcome model | Seed | Epoch 1 | Epoch 16 |
| --- | ---: | ---: | ---: |
| D / F | 2101 | 0.6124 | 0.4314 |
| D / F | 2107 | 0.6069 | 0.4534 |
| D / F | 2111 | 0.5847 | 0.4198 |
| E / G | 2101 | 0.8218 | 0.5116 |
| E / G | 2107 | 0.8327 | 0.5417 |
| E / G | 2111 | 0.8366 | 0.5338 |
| H | 2101 | 0.7594 | 0.4176 |
| H | 2107 | 0.8948 | 0.5016 |
| H | 2111 | 0.8220 | 0.4719 |

![Phase 69 · What did the controllers learn during training? · 1](figures/69-1.png)

Source: master notebook, cells 287–288 (one-based). [Date provenance](README.md#dates).
