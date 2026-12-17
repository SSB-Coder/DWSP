[All phases](README.md) · Milestone 5 · Phase 51

# Can the graph predict intervention effects?

Before scoring, we locked forecasts on 40 unseen CounterFact subjects. At four layers per subject we measured the effect of suppressing the highest-energy MLP group, suppressing the mixer, or restoring a clean subject state after corrupting its embedding. Each subject contributes a rank correlation across 12 absolute effects. We average seeds and bootstrap the 40 subjects. A constant vector receives zero correlation.

Separately, I, K and L predicted the change in answer preference at depths 6, 12, 18 and 24 after a real edit. The table compares signed-log absolute error with predicting zero change. Final change rank measures the correlation at depth 24.

*Historical record. Labels and evaluation panels can change between milestones.*

| Controller | Impact rank [95%] | Post-edit error | Zero-change error | Final change rank |
| --- | ---: | ---: | ---: | ---: |
| D · Numeric graph | 0.492 [0.404, 0.572] | – | – | – |
| E · Structure | 0.447 [0.361, 0.527] | – | – | – |
| F · Weights | 0.437 [0.348, 0.522] | – | – | – |
| G · Activations | 0.447 [0.358, 0.531] | – | – | – |
| H · Gradients | 0.437 [0.348, 0.522] | – | – | – |
| I · Interventions | 0.459 [0.371, 0.541] | 0.581 | 1.040 | 0.049 |
| J · Interference | 0.465 [0.374, 0.548] | – | – | – |
| K · Graph + feedback | 0.444 [0.353, 0.529] | 0.612 | 1.084 | 0.084 |
| L · Random + feedback | 0.508 [0.424, 0.586] | 0.570 | 1.001 | 0.370 |

![Phase 51 · Can the graph predict intervention effects? · 1](figures/51-1.png)

Source: master notebook, cells 230–231 (one-based). [Date provenance](README.md#dates).
