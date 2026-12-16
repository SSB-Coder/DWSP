[All phases](README.md) · Milestone 3 · Phase 34

# Which controller edited most reliably?

Every controller proposed an edit for the same 200 new CounterFact subjects. The original model won on 0.0% of source prompts, 12.0% of hidden rephrases, 87.3% of neighbors and 60.6% of prefixed neighbors. In the scatterplots each point represents a subject and seed. Values above the diagonal moved toward the requested answer. Winning the rephrase alone does not qualify as strict. We froze all actions before validation, then locked the cutoffs before the test measurements. No hidden benchmark answers or post-edit probes were used for test decisions. All subjects were evaluated in isolation. The three tables report 100 selected edits, 200 forced edits and the validation cutoff. Rates include skipped subjects at their original values.

Strict success requires a win over the old completion on the source, a newly won hidden rephrasing and no previously correct hidden neighbor lost. Harmful means at least one such loss. Lost counts individual answers. Each subject has eight hidden neighbors and eight CounterFact+ prompts prefixed with the requested fact. These preference tests compare mean log probability per token. Batching the CounterFact+ and ordinary prompts together changed the original margins by up to 0.1875 log-probability units on the four diagnostic cases, with no change to which completion won in 40 comparisons. Each edit was scored against the same batching before and after.

The 320 fresh test names across CounterFact, zsRE and MQuAKE had no matches among 1,640 historical names after normalizing case and whitespace. Aliases may still overlap. We screened CounterFact for compatible token boundaries and a losing source answer. We screened zsRE for an incorrect source completion. The resulting panels are conditional samples.

The primary comparison is G minus H. Forcing both to edit all 200 subjects gave **-6.0 [-11.3, -0.7]** as the difference in strict successes per 200. Paired intervals use 5,000 subject resamples holding decisions fixed after averaging over seeds. They describe subject variation. No multiple-comparison correction was applied to secondary contrasts. A, B and D retain their earlier trained checkpoints. C is deterministic with a neutral layer-0 update and ranks cases by the original source margin.

*Historical record. Labels and evaluation panels can change between milestones.*

### Selected edits

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Original d1 | 100.0 | 7.3 | 15.7 | 26.3 | 18.5% | 20.3% | 85.8% | 57.9% |
| B · Old random head | 100.0 | 10.0 | 23.0 | 38.7 | 25.3% | 21.3% | 85.1% | 58.3% |
| C · Fixed layer 0 | 100.0 | 17.0 | 22.0 | 43.0 | 29.5% | 28.0% | 85.1% | 59.1% |
| D · Numerical | 100.0 | 10.7 | 17.7 | 34.0 | 23.3% | 22.7% | 85.3% | 58.1% |
| E · Richer request | 100.0 | 10.7 | 16.7 | 27.0 | 20.8% | 21.7% | 85.7% | 57.6% |
| F · Action forecast | 100.0 | 9.7 | 17.7 | 29.7 | 18.7% | 21.0% | 85.6% | 57.4% |
| G · d1 + feedback | 100.0 | 7.7 | 15.3 | 25.3 | 15.7% | 19.8% | 85.8% | 57.7% |
| H · Random + feedback | 100.0 | 16.7 | 25.3 | 54.0 | 25.7% | 29.3% | 84.0% | 55.5% |

### Forced on the same 200 subjects

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Original d1 | 200.0 | 24.7 | 38.7 | 64.7 | 41.8% | 35.0% | 83.8% | 55.1% |
| B · Old random head | 200.0 | 25.3 | 48.7 | 79.7 | 46.5% | 36.7% | 82.9% | 54.1% |
| C · Fixed layer 0 | 200.0 | 25.0 | 39.0 | 70.0 | 42.0% | 34.5% | 83.6% | 54.9% |
| D · Numerical | 200.0 | 25.0 | 44.3 | 80.3 | 46.5% | 36.7% | 82.8% | 54.0% |
| E · Richer request | 200.0 | 25.7 | 38.3 | 64.7 | 44.5% | 38.3% | 83.8% | 54.9% |
| F · Action forecast | 200.0 | 24.7 | 37.7 | 61.7 | 42.5% | 37.3% | 84.0% | 54.9% |
| G · d1 + feedback | 200.0 | 22.7 | 36.3 | 60.0 | 37.3% | 34.8% | 83.9% | 55.3% |
| H · Random + feedback | 200.0 | 28.7 | 51.7 | 109.0 | 49.0% | 43.8% | 80.9% | 51.4% |

### With abstention

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Nearby | CF+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Original d1 | 40.0 | 2.3 | 7.0 | 13.3 | 6.3% | 14.8% | 86.5% | 59.2% |
| B · Old random head | 144.3 | 17.3 | 34.0 | 59.0 | 35.5% | 28.3% | 83.9% | 56.4% |
| C · Fixed layer 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0% | 12.0% | 87.3% | 60.6% |
| D · Numerical | 102.0 | 12.0 | 19.3 | 38.0 | 24.5% | 24.0% | 85.1% | 57.8% |
| E · Richer request | 129.7 | 15.0 | 22.0 | 38.0 | 27.0% | 27.0% | 85.0% | 56.5% |
| F · Action forecast | 177.3 | 20.3 | 33.3 | 51.7 | 37.0% | 33.0% | 84.4% | 55.3% |
| G · d1 + feedback | 149.0 | 14.7 | 28.0 | 44.7 | 26.5% | 27.3% | 84.8% | 56.4% |
| H · Random + feedback | 35.7 | 5.3 | 8.7 | 21.0 | 9.5% | 17.2% | 86.1% | 58.5% |

### Seed results on selected edits

| Run | Strict | Harmful | Lost | zsRE strict |
| --- | ---: | ---: | ---: | ---: |
| A2101 | 6 | 16 | 29 | 0 |
| A2107 | 9 | 17 | 29 | 0 |
| A2111 | 7 | 14 | 21 | 0 |
| B2101 | 9 | 20 | 31 | 0 |
| B2107 | 8 | 24 | 39 | 2 |
| B2111 | 13 | 25 | 46 | 1 |
| C2101 | 17 | 22 | 43 | 0 |
| D2101 | 11 | 17 | 32 | 0 |
| D2107 | 10 | 15 | 31 | 0 |
| D2111 | 11 | 21 | 39 | 0 |
| E2101 | 14 | 24 | 46 | 0 |
| E2107 | 7 | 9 | 10 | 0 |
| E2111 | 11 | 17 | 25 | 0 |
| F2101 | 16 | 26 | 57 | 0 |
| F2107 | 7 | 14 | 17 | 0 |
| F2111 | 6 | 13 | 15 | 0 |
| G2101 | 12 | 11 | 14 | 0 |
| G2107 | 7 | 24 | 48 | 0 |
| G2111 | 4 | 11 | 14 | 0 |
| H2101 | 13 | 11 | 18 | 0 |
| H2107 | 17 | 26 | 61 | 0 |
| H2111 | 20 | 39 | 83 | 0 |

| Selected comparison | Strict Δ [95%] | Harmful Δ [95%] | Lost Δ [95%] |
| --- | ---: | ---: | ---: |
| G − A | +0.3 [-4.0, +4.3] | -0.3 [-6.0, +5.3] | -1.0 [-18.3, +15.3] |
| G − B | -2.3 [-8.0, +3.0] | -7.7 [-15.0, -1.0] | -13.3 [-31.7, +2.3] |
| G − C | -9.3 [-17.3, -2.0] | -6.7 [-17.0, +2.7] | -17.7 [-43.3, +3.7] |
| G − D | -3.0 [-9.0, +2.3] | -2.3 [-9.3, +4.7] | -8.7 [-32.0, +10.7] |
| G − E | -3.0 [-7.3, +1.0] | -1.3 [-5.3, +2.7] | -1.7 [-10.0, +7.0] |
| G − F | -2.0 [-5.7, +1.3] | -2.3 [-6.3, +1.3] | -4.3 [-13.7, +4.3] |
| G − H | -9.0 [-14.0, -4.7] | -10.0 [-17.0, -3.0] | -28.7 [-47.7, -11.3] |

### Exploratory analysis · separate selection from edit construction

Every action was measured on every subject, so we can hold the proposed weight change fixed and vary who chooses the 100 subjects. This diagnostic reuses test data after scoring. It cannot replace the pre-specified comparison.

| Select | Apply | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: | ---: |
| G | G | 7.7 | 15.3 | 25.3 |
| G | H | 14.0 | 22.7 | 51.3 |
| H | G | 11.7 | 15.0 | 23.3 |
| H | H | 16.7 | 25.3 | 54.0 |
| C | G | 17.7 | 22.0 | 40.3 |
| C | H | 17.3 | 29.7 | 65.0 |
| A | G | 8.3 | 15.3 | 24.7 |
| A | H | 12.0 | 23.0 | 50.7 |

Replacing G’s selection with the original Qwen margin ranking from C changes G from 7.7 to 17.7 strict successes and from 15.3 to 22.0 harmful edits. We can also split the H minus G gap into two parts. We swapped the selection rule first and then the edit constructor, repeated the swaps in reverse order and averaged the two contributions. The following table uses **H minus G**, so a positive harm difference means H damaged more facts.

| H minus G | Strict Δ [95%] | Harmful Δ [95%] | Lost Δ [95%] |
| --- | ---: | ---: | ---: |
| Selection | +3.3 [+0.2, +7.0] | +1.2 [-3.3, +5.7] | +0.3 [-10.8, +10.7] |
| Edit construction | +5.7 [+2.2, +9.5] | +8.8 [+4.2, +13.3] | +28.3 [+16.2, +42.5] |
| Total H minus G | +9.0 [+4.7, +14.0] | +10.0 [+3.0, +17.0] | +28.7 [+11.3, +47.7] |

The second check scores the same proposals using only their forecast of strict success. The registered ranking combines success with harm, severity and the layer scorer. Removing those terms raised both success and damage. We did not tune weights or thresholds on these results.

| Controller | Ranking | Strict | Harmful | Lost |
| --- | ---: | ---: | ---: | ---: |
| F | Strict probability | 13.7 | 23.7 | 41.7 |
| F | Locked score | 9.7 | 17.7 | 29.7 |
| G | Strict probability | 15.0 | 22.0 | 41.3 |
| G | Locked score | 7.7 | 15.3 | 25.3 |
| H | Strict probability | 18.0 | 31.7 | 74.7 |
| H | Locked score | 16.7 | 25.3 | 54.0 |

![Phase 34 · Which controller edited most reliably? · 1](figures/34-1.png)

Source: master notebook, cells 180–181 (one-based). [Date provenance](README.md#dates).
