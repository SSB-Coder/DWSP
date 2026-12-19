[All phases](README.md) · Milestone 8 · Phase 75

# Can d1 learn from generated answers?

We froze the d1-Omni-600M request encoder. For each seed we adapted a pretrained head M and a matched head N that started with random weights. Both used the same Qwen traces, graph inputs, eight supervised epochs and feedback from 256 training requests each. The original training pool contained 400 requests and 20 clean reversals. Head drift is the L2 change of the tracked head parameters.

A and B rebuild the two Milestone 7 revision controllers. A 16-epoch outcome model uses 768 earlier sparse trials and 512 feedback edits per seed. E, F and G continue for 12 epochs on the 480 strength trials. They compare the consequences of different strengths within a request. F and G additionally learn source, rephrase, joint prefix and nearby prefix loss from generated answers. E omits this extra supervision. G uses the trained random-initialized head. The base controller and an auxiliary outcome network jointly score the edits.

C and D use A’s proposals unchanged. Each separate controller can take two additional gradient steps on predicted utility, accepting only increases. Execution uses the selected layer, continuous controls and group scores. No hidden test feedback entered revision. Look at the held-out comparisons to assess generalization. Loss values from different objectives are on different scales.

*Historical record. Labels and evaluation panels can change between milestones.*
