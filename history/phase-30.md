[All phases](README.md) · Milestone 3 · Phase 30

# Does the request influence the decision?

Versions E–H read four d1 representations of the request, subject and relation, original association and requested association. The additional three channels used scaled 8-bit storage. The d1 transformer reads those channels together with 24 Qwen layer markers, each derived from 52 activation, gradient and position features. The encoder stayed frozen. The trainable parameters include a rank-eight adaptation in the last decision block, scoring layers, a projection and control outputs.

Qwen supplies activations and gradients. d1 chooses a layer, matrix, direction controls, sparsity and strength. A fixed mathematical executor constructs and applies a rank-one update. The model works within these constraints.

On G, removing request vectors changed 93 of 600 first-layer choices. With the intact request G still chose layer 0 on 443 proposals. H chose layer 0 on 215. Both used up-projections in fewer than 4% of proposals. The heatmap shows layer choices on all proposals. Norm and entry counts use selected edits only. For the second table we removed all request vectors, shuffled them within the test panel, or zeroed the standardized layer index. Each pair of columns counts changed layer decisions and changed membership in the selected half across 600 proposals. A changed decision does not establish better accuracy.

*Historical record. Labels and evaluation panels can change between milestones.*

| Controller | Proposals | Up | Layer 0 | Layers used | Mean norm | Mean entries (M) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Original d1 | 600 | 0 | 532 | 4 | 0.953 | 8.24 |
| B · Old random head | 600 | 0 | 417 | 6 | 0.904 | 8.24 |
| C · Fixed layer 0 | 200 | 0 | 200 | 1 | 0.928 | 10.66 |
| D · Numerical | 600 | 0 | 381 | 8 | 0.971 | 8.28 |
| E · Richer request | 600 | 1 | 410 | 7 | 0.955 | 8.16 |
| F · Action forecast | 600 | 3 | 402 | 6 | 0.960 | 8.05 |
| G · d1 + feedback | 600 | 22 | 443 | 6 | 0.945 | 7.90 |
| H · Random + feedback | 600 | 11 | 215 | 13 | 1.021 | 8.20 |

| Controller | Zero layer | Zero selection | Shuffle layer | Shuffle selection | Position layer | Position selection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E · Richer request | 113 | 154 | 98 | 172 | 80 | 56 |
| F · Action forecast | 107 | 154 | 99 | 178 | 107 | 66 |
| G · d1 + feedback | 93 | 154 | 86 | 180 | 88 | 42 |
| H · Random + feedback | 21 | 24 | 21 | 24 | 173 | 96 |

![Phase 30 · Does the request influence the decision? · 1](figures/30-1.png)

Source: master notebook, cells 172–173 (one-based). [Date provenance](README.md#dates).
