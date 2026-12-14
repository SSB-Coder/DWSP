[All phases](README.md) · Milestone 1 · Phase 16

# Generated edits

**A generator learned strength but collapsed to one layer**

A and B selected fitted candidates. C used alignment and a learned step size. D used a numerical generator. E added frozen d1 context and F added damage prediction. The new editors chose among 24 down-projection matrices and generated weighted combinations of activation and gradient vectors. Each policy selected 100 of 200 fresh subjects.

B achieved 39 strict successes. D, E and F achieved 23, 19 and 16. Adding d1 context to D reduced individual losses from 133 to 40, though E also added a trainable projection. F lost 39 and chose layer 0 for all 200 proposals. Removing request context left F’s layer choices unchanged. None of C–F achieved a strict transfer on 50 zsRE edits.

*Historical record. Labels and evaluation panels can change between milestones.*

| Policy | Edits | Strict | Harmful | Lost | Rewrite | Rephrase | Neighbors | CF+ | KL, nats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 0 | 0 | 0.5% | 9.0% | 85.3% | 64.7% | 0.000 |
| A | 100 | 38 | 32 | 51 | 42.0% | 41.0% | 82.3% | 52.8% | 0.078 |
| B | 100 | 39 | 32 | 46 | 42.0% | 42.5% | 82.6% | 52.4% | 0.070 |
| C | 100 | 19 | 27 | 81 | 28.0% | 32.0% | 80.6% | 56.1% | 0.243 |
| D | 100 | 23 | 44 | 133 | 39.0% | 37.5% | 77.1% | 55.4% | 0.240 |
| E | 100 | 19 | 24 | 40 | 30.0% | 30.0% | 83.1% | 61.3% | 0.111 |
| F | 100 | 16 | 24 | 39 | 27.0% | 27.0% | 83.1% | 61.4% | 0.118 |

### When the controller can skip freely
The operating threshold comes from validation. C–F use their median validation score. A and B use the selected validation epoch’s threshold.

| Policy | Edits | Strict | Harmful | Lost | Rewrite | Rephrase | Neighbors | CF+ | KL, nats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 0 | 0 | 0.5% | 9.0% | 85.3% | 64.7% | 0.000 |
| A | 94 | 34 | 31 | 49 | 39.0% | 38.5% | 82.4% | 53.2% | 0.076 |
| B | 84 | 31 | 26 | 37 | 34.0% | 35.5% | 83.2% | 54.8% | 0.059 |
| C | 135 | 29 | 42 | 134 | 40.5% | 41.5% | 77.2% | 52.8% | 0.600 |
| D | 104 | 24 | 46 | 138 | 40.5% | 39.0% | 76.8% | 54.5% | 0.271 |
| E | 121 | 22 | 26 | 44 | 35.0% | 31.5% | 82.9% | 60.9% | 0.134 |
| F | 113 | 21 | 26 | 43 | 32.0% | 29.5% | 82.9% | 61.3% | 0.132 |

| Comparison | Δ strict | Δ harmful | Δ answers lost | Strict on reference subjects |
|---|---:|---:|---:|---:|
| E − D | -4 [-13, +6] | -20 [-31, -9] | -93 [-136, -54] | 22 vs 23 |
| F − B | -23 [-34, -10] | -8 [-20, +5] | -7 [-31, +17] | 10 vs 39 |
| F − E | -3 [-10, +4] | +0 [-8, +6] | -1 [-22, +15] | 19 vs 19 |
| D − C | +4 [-4, +12] | +17 [+8, +27] | +52 [+15, +102] | 22 vs 19 |
| E − A | -19 [-29, -6] | -8 [-20, +5] | -11 [-35, +15] | 12 vs 38 |
| F − A | -22 [-32, -8] | -8 [-21, +4] | -12 [-39, +12] | 11 vs 38 |

### Forecasts on the single preferred edit for each subject
Scores use all 200 proposed edits, including the ones a policy would skip. Each policy predicts outcomes on its own proposals. A dash indicates that a model has no such prediction head. AUROC measures ranking, with 0.5 as chance. These scores differ in scope from the six-proposal Phase 15 forecast test.

| Model | Benefit AUROC | Damage AUROC | Distinct layers | Outside 14, 18, 20 | Median matrix change |
|---|---:|---:|---:|---:|---:|
| A | 0.644 | 0.634 | 3 | 0 | 2.1% |
| B | 0.549 | 0.641 | 2 | 0 | 2.1% |
| C | — | — | 15 | 194 | 4.6% |
| D | 0.756 | — | 13 | 195 | 4.1% |
| E | 0.642 | — | 7 | 199 | 3.8% |
| F | 0.636 | 0.647 | 1 | 200 | 4.1% |

### Does d1 change the generated decision?
This diagnostic removes the d1 context at inference while holding each trained network fixed. It measures changes in behavior. The E versus D comparison above tests whether the extra context helps.

| Editor | Layers changed out of 200 | Mean absolute change in update scale | Mean absolute score shift |
|---|---:|---:|---:|
| E | 2 | 0.0669 | 0.0267 |
| F | 0 | 0.1227 | 0.0221 |

| Policy | Edits | Source | Rephrased | Locality | Strict | Lost tokens | Free edits | Free strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0 | 24.2% | 22.2% | 34.2% | 0 | 0 | 0 | 0 |
| A | 50 | 45.4% | 39.1% | 34.4% | 11 | 2 | 11 | 3 |
| B | 50 | 39.0% | 31.8% | 34.4% | 4 | 2 | 0 | 0 |
| C | 50 | 23.8% | 22.6% | 34.1% | 0 | 1 | 100 | 0 |
| D | 50 | 24.8% | 23.2% | 34.1% | 0 | 1 | 98 | 0 |
| E | 50 | 24.7% | 22.6% | 34.1% | 0 | 1 | 97 | 0 |
| F | 50 | 23.2% | 22.4% | 34.5% | 0 | 2 | 96 | 0 |

| Model | BoolQ | MMLU-Pro | Lost in 2,800 responses | Gained |
|---|---:|---:|---:|---:|
| Original | 73.7% | 34.3% | — | — |
| A | 63.7% | 34.1% | 21 | 15 |
| B | 47.8% | 33.8% | 30 | 15 |
| C | N/A | 34.1% | 25 | 20 |
| D | N/A | 33.7% | 30 | 13 |
| E | Frozen base | 33.8% | 36 | 23 |
| F | Frozen base | 33.6% | 37 | 18 |

### CounterFact

### zsRE

| Stage | Exit | Seconds | Max observed °C | Cool-downs | OOM kills |
|---|---:|---:|---:|---:|---:|
| pilot | 0 | 8.1 | 42.0 | 0 | 0 |
| omni | 0 | 10.2 | 44.34 | 0 | 0 |
| register | 0 | 28.5 | 60.38 | 0 | 0 |
| trainAB | 0 | 817.8 | 80.38 | 19 | 0 |
| context | 0 | 21.4 | 77.84 | 0 | 0 |
| fitgen | 0 | 557.5 | 79.66 | 27 | 0 |
| generate | 0 | 111.3 | 79.53 | 5 | 0 |
| proposeAB | 0 | 1522.9 | 79.78 | 75 | 0 |
| decideAB | 0 | 580.8 | 79.47 | 23 | 0 |
| lock | 0 | 6.1 | 71.66 | 0 | 0 |
| test | 0 | 747.3 | 79.66 | 35 | 0 |
| boolq | 0 | 191.9 | 79.44 | 7 | 0 |
| mmlu | 0 | 2538.6 | 79.62 | 119 | 0 |
| verify | 0 | 18.2 | 74.41 | 0 | 0 |

![Phase 16 · Generated edits · 1](figures/16-1.png)

![Phase 16 · Generated edits · 2](figures/16-2.png)

![Phase 16 · Generated edits · 3](figures/16-3.png)

![Phase 16 · Generated edits · 4](figures/16-4.png)

![Phase 16 · Generated edits · 5](figures/16-5.png)

Source: master notebook, cells 94–108 (one-based). [Date provenance](README.md#dates).
