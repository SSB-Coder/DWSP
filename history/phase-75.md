[All phases](README.md) · Milestone 8 · Phase 75

# Can d1 learn from generated answers?

We froze the d1-Omni-600M request encoder. For each seed we adapted a pretrained head M and a matched head N that started with random weights. Both used the same Qwen traces, graph inputs, eight supervised epochs and feedback from 256 training requests each. The original training pool contained 400 requests and 20 clean reversals. Head drift is the L2 change of the tracked head parameters.

A and B rebuild the two Milestone 7 revision controllers. A 16-epoch outcome model uses 768 earlier sparse trials and 512 feedback edits per seed. E, F and G continue for 12 epochs on the 480 strength trials. They compare the consequences of different strengths within a request. F and G additionally learn source, rephrase, joint prefix and nearby prefix loss from generated answers. E omits this extra supervision. G uses the trained random-initialized head. The base controller and an auxiliary outcome network jointly score the edits.

C and D use A’s proposals unchanged. Each separate controller can take two additional gradient steps on predicted utility, accepting only increases. Execution uses the selected layer, continuous controls and group scores. No hidden test feedback entered revision. Look at the held-out comparisons to assess generalization. Loss values from different objectives are on different scales.

*Historical record. Labels and evaluation panels can change between milestones.*

| Base head | Seed | Drift | Feedback cases | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M | 2101 | 5.845 | 256 | 31 | 75 | 119 |
| M | 2107 | 5.347 | 256 | 34 | 83 | 162 |
| M | 2111 | 5.772 | 256 | 40 | 70 | 103 |
| N | 2101 | 6.111 | 256 | 49 | 77 | 152 |
| N | 2107 | 6.175 | 256 | 36 | 86 | 190 |
| N | 2111 | 6.118 | 256 | 36 | 61 | 106 |

| Training stage | Seed | Epochs | Initial loss | Final loss |
| --- | ---: | ---: | ---: | ---: |
| A | 2101 | 16 | 0.8558 | 0.5193 |
| A | 2107 | 16 | 0.8409 | 0.5579 |
| A | 2111 | 16 | 0.8421 | 0.5331 |
| B | 2101 | 16 | 0.7652 | 0.4074 |
| B | 2107 | 16 | 0.8928 | 0.5130 |
| B | 2111 | 16 | 0.8492 | 0.4704 |
| E | 2101 | 12 | 0.7774 | 0.6564 |
| E | 2107 | 12 | 0.9694 | 0.7777 |
| E | 2111 | 12 | 0.8921 | 0.7135 |
| F | 2101 | 12 | 1.4161 | 1.1889 |
| F | 2107 | 12 | 1.6114 | 1.3474 |
| F | 2111 | 12 | 1.4965 | 1.2687 |
| G | 2101 | 12 | 1.3803 | 1.0847 |
| G | 2107 | 12 | 1.6307 | 1.2904 |
| G | 2111 | 12 | 1.5664 | 1.2597 |

![Phase 75 · Can d1 learn from generated answers? · 1](figures/75-1.png)

Source: master notebook, cells 307–308 (one-based). [Date provenance](README.md#dates).
