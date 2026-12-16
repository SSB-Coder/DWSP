[All phases](README.md) · Milestone 3 · Phase 30

# Does the request influence the decision?

Versions E–H read four d1 representations of the request, subject and relation, original association and requested association. The additional three channels used scaled 8-bit storage. The d1 transformer reads those channels together with 24 Qwen layer markers, each derived from 52 activation, gradient and position features. The encoder stayed frozen. The trainable parameters include a rank-eight adaptation in the last decision block, scoring layers, a projection and control outputs.

Qwen supplies activations and gradients. d1 chooses a layer, matrix, direction controls, sparsity and strength. A fixed mathematical executor constructs and applies a rank-one update. The model works within these constraints.

On G, removing request vectors changed 93 of 600 first-layer choices. With the intact request G still chose layer 0 on 443 proposals. H chose layer 0 on 215. Both used up-projections in fewer than 4% of proposals. The heatmap shows layer choices on all proposals. Norm and entry counts use selected edits only. For the second table we removed all request vectors, shuffled them within the test panel, or zeroed the standardized layer index. Each pair of columns counts changed layer decisions and changed membership in the selected half across 600 proposals. A changed decision does not establish better accuracy.

*Historical record. Labels and evaluation panels can change between milestones.*
