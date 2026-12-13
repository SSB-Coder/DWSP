[All phases](README.md) · Milestone 1 · Phase 07

# First training

**Scores moved while the top choices stayed fixed**

Training updated 1,052,673 parameters of the native scorer while keeping the backbone frozen. On 12 held-out cases, the learned scores changed without changing the winners. The controller selected the right row on **4 of 9** faults, chose the exact inverse on none and left none of three clean cases alone. Margin recovery was 44.6% against 75% for the measured rule.

*Historical record. Labels and evaluation panels can change between milestones.*

![Phase 07 · First training · 1](figures/07-1.png)

![Phase 07 · First training · 2](figures/07-2.png)

Source: master notebook, cells 43–46 (one-based). [Date provenance](README.md#dates).
