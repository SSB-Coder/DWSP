[All phases](README.md) · Milestone 2 · Phase 23

# Where did the controller actually write?

The online policy could choose an up- or down-projection, one or two layers, a continuous strength and an input-retention fraction. The executor takes outer products of activation and gradient directions. It scales a two-layer proposal to the norm budget of the first layer. Each real BF16 edit was restored and checked bit for bit.

Exploration tried the up-projection in 57 of 192 training actions and two layers in 46. At deterministic test time those choices occurred on **0 and 0 of 600** proposals. The initial biases favored one down-projection. The short training schedule leaves their influence unresolved.

The right panel shows all 300 matched supervised edits across three seeds. Dots above the diagonal moved toward the requested answer. A positive hidden margin still needs a source win and preserved neighbors to count as strict.

The five count columns cover all proposals. The last two columns summarize actual matched edits. Previous F is one frozen checkpoint. The other rows pool three runs on the same subjects.

*Historical record. Labels and evaluation panels can change between milestones.*

| Policy | Proposals | Layer 0 | Distinct layers | Up matrix | Two layers | Changed entries (M) | Norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous F | 200 | 118 | 7 | 0 | 0 | 8.18 | 0.887 |
| Supervised d1 | 600 | 546 | 4 | 0 | 0 | 8.23 | 0.949 |
| Offline bandit | 600 | 546 | 4 | 0 | 0 | 7.78 | 0.691 |
| Preservation | 600 | 550 | 4 | 0 | 0 | 7.45 | 0.514 |
| Online bandit | 600 | 541 | 4 | 0 | 0 | 7.02 | 0.885 |

First matched example of each observed outcome in test order. Positive margins favor the requested answer.

| Subject | ID | Event | Layer | Strength | Entries | Hidden margin | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Peter Laughner | 16240 | strict | 0 | 1.0733 | 8,397,229 | -1.12 → +0.19 | 0 |
| Raoul Pugno | 6442 | harm | 0 | 1.0308 | 8,273,757 | -1.31 → -0.69 | 1 |

![Phase 23 · Where did the controller actually write? · 1](figures/23-1.png)

Source: master notebook, cells 150–151 (one-based). [Date provenance](README.md#dates).
