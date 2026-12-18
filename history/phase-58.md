[All phases](README.md) · Milestone 6 · Phase 58

# How much of d1 learned?

A, B and D reuse stored earlier controllers. C applies a fixed layer-zero change. E and F adapt low-rank components in both decision layers. G and H train all decision head parameters. The pretrained request encoder stays fixed in each trained version. F, H and N start with a randomly initialized decision head. A random initialization still receives training. Drift is the Euclidean distance moved by trainable head parameters in supervised training. The plotted loss uses the shared paired training set, with different objective terms across variants. It does not measure test performance.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | Trainable head | All trainable | Head Δ L2 | Initial loss | Final loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| E · Expanded d1 | 166,913 | 321,053 | 5.587 | 2.812 | 2.408 |
| F · Expanded random | 166,913 | 321,053 | 5.565 | 2.728 | 2.370 |
| G · Full d1 head | 26,248,193 | 26,402,333 | 2.970 | 2.800 | 2.341 |
| H · Full random head | 26,248,193 | 26,402,333 | 2.919 | 2.709 | 2.197 |
| I · Dynamic graph | 166,913 | 321,053 | 5.632 | 2.813 | 2.411 |
| J · Outcome prediction | 166,913 | 386,978 | 5.157 | 3.125 | 2.611 |
| K · Sparse groups | 166,913 | 419,778 | 5.650 | 2.853 | 2.468 |
| L · Direct rank one | 166,913 | 386,978 | 6.194 | 2.608 | 2.205 |
| M · Combined d1 | 166,913 | 419,778 | 5.654 | 2.856 | 2.472 |
| N · Combined random | 166,913 | 419,778 | 6.133 | 2.775 | 2.403 |

![Phase 58 · How much of d1 learned? · 1](figures/58-1.png)

Source: master notebook, cells 252–253 (one-based). [Date provenance](README.md#dates).
