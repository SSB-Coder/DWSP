[All phases](README.md) · Milestone 9 · Phase 85

# Reproducibility and transfer

The standard scorer reran 16 CounterFact and four zsRE subjects after a fresh load, across all 12 controller and seed combinations. We compared original scores, changed weights as measured by the saved delta summaries, edited scores and rollback. The evidence verifies sampled replay and offline analysis. Separately, the final table compares rebuilding the M8 recipes on the same 100 validation inputs before calibration. These training runs are not bitwise reproducible. Small numerical discrepancies in the first epoch and later differences in online feedback prevent treating a retrained controller as a saved checkpoint.

**Answer checks.** Greedy generation allows 12 new tokens. Prefix checks ignore case and require a word boundary. New joint means strict success plus both target prefixes together for the first time. The generated neighbor loss count spans 200 prompts. zsRE uses teacher-forced exact tokens for the source and previously incomplete rephrase with no lost correct locality tokens. The multi-hop test counts accepted answer prefixes on MQuAKE. These are local metrics on real datasets.

**Inspect the answer.** In case 15090, A and E changed layer 23. The source completion switched from “Adobe Systems, Inc.” to twelve repetitions of “Sega.” Both passed the prefix check. In case 4795, F changed layer 22. It generated the requested prefix on both prompts, but the hidden margin tied at zero and it lost one neighbor. No policy produced a multi-hop target on this MQuAKE subset.

**Retention checks.** MMLU-Pro repeats 140 questions under three separate edits per policy. BoolQ uses all validation items on the original and two adapted d1 heads shared across arms. These repeated observations cannot be treated as independent trials.

*Historical record. Labels and evaluation panels can change between milestones.*

**Selected edits on zsRE** · The last column reports the first hidden answer token.

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Locality | Hidden first token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M7 G rebuilt | 100.0 | 0.0 | 2.0 | 2.0 | 28.1% | 27.2% | 35.7% | 0.0% |
| E · Paired strengths + joint calibration | 100.0 | 0.0 | 2.7 | 2.7 | 28.1% | 27.0% | 35.7% | 0.0% |
| F · E + generated-answer training | 100.0 | 0.0 | 2.3 | 2.3 | 28.0% | 27.1% | 35.7% | 0.0% |
| G · F with random-initialized trained head | 100.0 | 0.3 | 4.7 | 7.0 | 28.3% | 26.6% | 35.2% | 2.2% |

| First seed | Strict / 100 | Source | Hidden | Both | New joint | Neighbor losses | MQuAKE any / 50 | MQuAKE hits / 150 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A | 16 | 6 | 2 | 1 | 1 | 2 | 0 | 0 |
| E | 12 | 5 | 3 | 1 | 1 | 4 | 0 | 0 |
| F | 13 | 5 | 3 | 1 | 0 | 2 | 0 | 0 |
| G | 10 | 13 | 6 | 3 | 1 | 4 | 0 | 0 |

| First seed | MMLU-Pro right / 420 | Change (pp) | Right to wrong | Wrong to right | Unique questions lost | BoolQ right / 3,270 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 126 | +0.00 | 0 | 0 | 0 | 2409 |
| A | 128 | +0.48 | 1 | 3 | 1 | 2370 |
| E | 120 | -1.43 | 7 | 1 | 5 | 2370 |
| F | 120 | -1.43 | 7 | 1 | 7 | 2370 |
| G | 128 | +0.48 | 3 | 5 | 3 | 1943 |

| Rebuild vs M8 | Same layer / 100 | Exact proposal records / 100 | Mean absolute score change |
| --- | ---: | ---: | ---: |
| A2101 | 52 | 0 | 0.201 |
| E2101 | 59 | 0 | 0.165 |
| F2101 | 60 | 0 | 0.198 |
| G2101 | 59 | 0 | 0.260 |
| A2107 | 52 | 0 | 0.243 |
| E2107 | 59 | 0 | 0.223 |
| F2107 | 57 | 0 | 0.268 |
| G2107 | 52 | 0 | 0.242 |
| A2111 | 35 | 0 | 0.340 |
| E2111 | 46 | 0 | 0.314 |
| F2111 | 40 | 0 | 0.387 |
| G2111 | 50 | 0 | 0.319 |

**Reading the rebuild table** · Exact proposal records compare all saved proposal fields before calibration. A different numeric score counts as a difference. The final column is the mean absolute difference in raw score.

**Independent reload** · 240/240 exact changes and scores. The one selected strict zsRE hit (G2111, case 12407) generated both target prefixes. The source continuation then repeated part of the name.

![Phase 85 · Reproducibility and transfer · 1](figures/85-1.png)

Source: master notebook, cells 335–336 (one-based). [Date provenance](README.md#dates).
