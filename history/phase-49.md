[All phases](README.md) · Milestone 5 · Phase 49

# How the twelve controllers learned

A and B reuse Milestone 4 adapters. C ranks a fixed layer-zero edit by the starting margin. D uses a numerical network. E through J each get a single relation, while K and L get all six. The graph aggregates neighbors using fixed weights. A learned projection feeds these messages into d1’s decision transformer. L starts with a randomly initialized decision head and shares the pretrained request encoder.

For D through L we trained three seeds for eight epochs on 5,196 prior edit trials including 20 clean controls. We reused 1,200 intervention labels and four-depth observations from 1,000 of those edits. K and L then received 64 actual feedback trials each per seed. We increased the loss for neighbor damage relative to Milestone 4. The comparison with A changes both training and inputs. Phase 54 isolates the wiring at inference.

*Historical record. Labels and evaluation panels can change between milestones.*

| Arm | Paired loss first | Last | Intervention loss first | Last |
| --- | ---: | ---: | ---: | ---: |
| D · Numeric graph | 2.4515 | 1.8814 | 0.0639 | 0.0302 |
| E · Structure | 2.4060 | 1.9919 | 0.1289 | 0.0329 |
| F · Weights | 2.4054 | 1.9762 | 0.1293 | 0.0335 |
| G · Activations | 2.4073 | 2.0002 | 0.1283 | 0.0331 |
| H · Gradients | 2.4075 | 1.9922 | 0.1300 | 0.0336 |
| I · Interventions | 2.4055 | 1.9856 | 0.1285 | 0.0329 |
| J · Interference | 2.4053 | 1.9830 | 0.1293 | 0.0330 |
| K · Graph + feedback | 2.4052 | 1.9852 | 0.1289 | 0.0328 |
| L · Random + feedback | 2.3169 | 1.9157 | 0.0847 | 0.0226 |

| Arm | Seed | Feedback trials | Strict | Harmful | Up projection | Mean reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| K | 2101 | 64 | 4 | 25 | 7 | -0.693 |
| K | 2107 | 64 | 8 | 25 | 10 | -0.556 |
| K | 2111 | 64 | 6 | 27 | 6 | -0.633 |
| L | 2101 | 64 | 4 | 30 | 8 | -0.799 |
| L | 2107 | 64 | 10 | 24 | 6 | -0.501 |
| L | 2111 | 64 | 6 | 26 | 5 | -0.644 |

![Phase 49 · How the twelve controllers learned · 1](figures/49-1.png)

Source: master notebook, cells 226–227 (one-based). [Date provenance](README.md#dates).
