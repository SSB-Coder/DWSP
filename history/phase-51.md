[All phases](README.md) · Milestone 5 · Phase 51

# Can the graph predict intervention effects?

Before scoring, we locked forecasts on 40 unseen CounterFact subjects. At four layers per subject we measured the effect of suppressing the highest-energy MLP group, suppressing the mixer, or restoring a clean subject state after corrupting its embedding. Each subject contributes a rank correlation across 12 absolute effects. We average seeds and bootstrap the 40 subjects. A constant vector receives zero correlation.

Separately, I, K and L predicted the change in answer preference at depths 6, 12, 18 and 24 after a real edit. The table compares signed-log absolute error with predicting zero change. Final change rank measures the correlation at depth 24.

*Historical record. Labels and evaluation panels can change between milestones.*
