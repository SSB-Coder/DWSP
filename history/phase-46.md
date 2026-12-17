[All phases](README.md) · Milestone 5 · Phase 46

# How we represented Qwen’s weights

Each of Qwen’s 24 MLP down projections contributes eight groups of 768 input channels. We use these 192 nodes to summarize relationships between weights. A group can connect to up to eight other groups per relation. Each row distributes one unit of weight unless it has no destination. The maps pool groups into layers. All inputs used to choose edges came from the original Qwen weights or 192 training prompts. The graph stays fixed on new subjects.

For each request the graph carries four measurements per group, including activations at the subject and prompt end, a weight-scaled contribution and reference energy. The controller also receives the earlier trace and gradient features. Across 320 fresh traces, 317 first tokens matched cached generation on replay. Mean quantization error was 2.0%.

*Historical record. Labels and evaluation panels can change between milestones.*
