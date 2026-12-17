[All phases](README.md) · Milestone 5 · Phase 46

# How we represented Qwen’s weights

Each of Qwen’s 24 MLP down projections contributes eight groups of 768 input channels. We use these 192 nodes to summarize relationships between weights. A group can connect to up to eight other groups per relation. Each row distributes one unit of weight unless it has no destination. The maps pool groups into layers. All inputs used to choose edges came from the original Qwen weights or 192 training prompts. The graph stays fixed on new subjects.

For each request the graph carries four measurements per group, including activations at the subject and prompt end, a weight-scaled contribution and reference energy. The controller also receives the earlier trace and gradient features. Across 320 fresh traces, 317 first tokens matched cached generation on replay. Mean quantization error was 2.0%.

*Historical record. Labels and evaluation panels can change between milestones.*

| Graph | Edges | Active sources | Same layer | Forward | Mean depth gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structure | 1472 | 184 | 0.0% | 100.0% | 1.00 |
| Weight | 1536 | 192 | 5.3% | 45.5% | 7.28 |
| Activation | 1536 | 192 | 28.9% | 32.0% | 2.42 |
| Gradient | 1536 | 192 | 5.7% | 42.1% | 6.50 |
| Causal | 1472 | 184 | 0.0% | 100.0% | 1.11 |
| Interference | 1536 | 192 | 37.8% | 24.7% | 0.88 |

![Phase 46 · How we represented Qwen’s weights · 1](figures/46-1.png)

Source: master notebook, cells 220–221 (one-based). [Date provenance](README.md#dates).
