[All phases](README.md) · Milestone 6 · Phase 58

# How much of d1 learned?

A, B and D reuse stored earlier controllers. C applies a fixed layer-zero change. E and F adapt low-rank components in both decision layers. G and H train all decision head parameters. The pretrained request encoder stays fixed in each trained version. F, H and N start with a randomly initialized decision head. A random initialization still receives training. Drift is the Euclidean distance moved by trainable head parameters in supervised training. The plotted loss uses the shared paired training set, with different objective terms across variants. It does not measure test performance.

*Historical record. Labels and evaluation panels can change between milestones.*
