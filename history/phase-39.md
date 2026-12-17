[All phases](README.md) · Milestone 4 · Phase 39

# Learning from real changes to the weights

We paired edits with the same layer, matrix and controls except strength on 100 training subjects. We learned from 1,000 new edits with before and after trajectories, 4,176 historical trials and 20 clean controls. Each new supervised model trained for nine epochs. I and J then received 64 fresh rewards per seed on training subjects. J starts with a random decision head and shares the pretrained request encoder. A and B reuse Milestone 3 checkpoints. C uses the original margin to rank a fixed update at layer zero. Higher strength produced three extra strict successes and 99 more harmful edits in training.

*Historical record. Labels and evaluation panels can change between milestones.*

| Dose | Trials | Strict | Harmful | Lost | Mean relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lower | 500 | 31 | 179 | 400 | 1.9% |
| Higher | 500 | 34 | 278 | 906 | 4.4% |

| Arm | Seed | Feedback trials | Strict | Harmful | Up projection | Mean reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| I | 2101 | 64 | 5 | 28 | 9 | -0.487 |
| I | 2107 | 64 | 6 | 28 | 4 | -0.501 |
| I | 2111 | 64 | 4 | 27 | 2 | -0.534 |
| J | 2101 | 64 | 5 | 32 | 6 | -0.668 |
| J | 2107 | 64 | 3 | 33 | 5 | -0.757 |
| J | 2111 | 64 | 5 | 25 | 2 | -0.472 |

![Phase 39 · Learning from real changes to the weights · 1](figures/39-1.png)

Source: master notebook, cells 198–199 (one-based). [Date provenance](README.md#dates).
