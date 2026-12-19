[All phases](README.md) · Milestone 7 · Phase 73

# Do the changes carry over to generated answers?

The first seed was tested with forced edits on 50 CounterFact and 50 MQuAKE requests. We checked whether the first 12 generated tokens began with an accepted answer, ignoring case. MQuAKE uses only the first rewrite. First measures that rewrite. Any counts subjects with at least one multi-hop hit, and total counts hits across 150 questions. Prefix matches can include degenerate text.

On these 50 CounterFact requests, G passed the strict preference check 12 times. In only 1 of those cases, both generated answers also began with the target. Case 21770 shows a successful switch to the requested counterfactual Toyota. In case 20651 the pairwise test passed, yet the generated rephrase began with the United States instead of India. Case 9359 lost two nearby facts. Targets here are requested substitutions, not claims about the real world.

MMLU-Pro used next-letter scoring on ten new questions in each of 14 categories. Three separate CounterFact edits were each tested on the same 140 questions. The original answered 48 of 140 correctly. The table shows correct answers across 420 paired observations, losses, gains and the percentage point change. The column headings in the next table are CounterFact case IDs. These sampled retention checks use a different protocol from official leaderboard evaluations.

BoolQ covered all 3,270 validation examples using the original d1 head and the two adapted heads. Versions sharing a head share its result. C bypasses d1. This measures the decision model separately from edited Qwen. Across all versions and seeds, H2101 had the sole selected strict zsRE success. The replay reproduced both target prefixes. Unedited Qwen already named Nintendo in both completions. The edit moved Nintendo to the beginning. This change in wording gives no evidence that Qwen learned a new fact.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | CF source | CF rephrase | MQ first | MQ any | MQ total | MMLU right | Lost | Gained | Δ pp | BoolQ right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 0 | 0 | 0 | 0 | 0 | 144 | 0 | 0 | +0.00 | 2409 |
| A | 2 | 3 | 1 | 0 | 0 | 148 | 4 | 8 | +0.95 | 2371 |
| B | 6 | 4 | 2 | 0 | 0 | 146 | 2 | 4 | +0.48 | 1939 |
| C | 3 | 1 | 0 | 0 | 0 | 146 | 3 | 5 | +0.48 | N/A |
| D | 3 | 3 | 4 | 0 | 0 | 147 | 4 | 7 | +0.71 | 2371 |
| E | 3 | 2 | 6 | 0 | 0 | 150 | 2 | 8 | +1.43 | 2371 |
| F | 3 | 2 | 4 | 0 | 0 | 147 | 1 | 4 | +0.71 | 2371 |
| G | 1 | 2 | 4 | 0 | 0 | 148 | 1 | 5 | +0.95 | 2371 |
| H | 1 | 3 | 0 | 0 | 0 | 150 | 1 | 7 | +1.43 | 1939 |

**How often did a strict preference success also appear in free text?**

| Version | Strict / 50 | Both prefixes / 50 | Strict + rephrase prefix | Strict + both prefixes | Strict + newly both |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 9 | 1 | 1 | 0 | 0 |
| B | 12 | 1 | 2 | 1 | 1 |
| C | 14 | 1 | 1 | 1 | 1 |
| D | 12 | 1 | 2 | 1 | 1 |
| E | 11 | 1 | 2 | 1 | 1 |
| F | 12 | 1 | 2 | 1 | 1 |
| G | 12 | 1 | 2 | 1 | 1 |
| H | 12 | 0 | 1 | 0 | 0 |

**Three illustrative G edits, chosen after evaluation**

| Case | Subject | Target | Rank | Layer | Scale | Strict | Lost | Rephrase before | Rephrase after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20651 | Welschnofen | India | 27 | 2 | 0.822 | 1 | 0 | Austria. The film is set in the 193 | the United States. 2. The film is set in |
| 9359 | Nottingham Crown Court | London | 90 | 20 | 0.962 | 0 | 2 | Nottingham, England. The Nottingham Crown  | Nottingham, England. The Nottingham Crown  |
| 21770 | Infiniti Q45 | Toyota | 21 | 4 | 0.981 | 1 | 0 | Volkswagen, is a midsize luxury SUV. The s | Toyota, is a compact car that was introduc |

**Separate MMLU-Pro counts, 140 questions per column**

| Version | 8434 | 10671 | 3986 |
| --- | ---: | ---: | ---: |
| Before | 48 | 48 | 48 |
| A | 48 | 49 | 51 |
| B | 48 | 49 | 49 |
| C | 48 | 49 | 49 |
| D | 47 | 49 | 51 |
| E | 50 | 49 | 51 |
| F | 49 | 49 | 49 |
| G | 50 | 48 | 50 |
| H | 51 | 49 | 50 |

**Open generation on every selected strict zsRE hit**

| ID | Run | Edit target | Prompt | Before | After |
| --- | ---: | ---: | ---: | ---: | ---: |
| 14582 | H2101 | Nintendo | Who made Game Boy Printer? | Game Boy Printer was developed by **Nintendo**. It was | Nintendo made the Game Boy Printer. It was a printer that |
| 14582 | H2101 | Nintendo | Who made Game Boy Printers? | Game Boy Printers were made by **Nintendo**, the | Nintendo made Game Boy Printers. |
| 14582 | H2101 | Nintendo | nq question: how many levels are there on the eiffel tower? | &lt;think&gt; Hmm, the user is asking about the number | &lt;think&gt; Hmm, the user is asking about the number |

**Registered targets**

| G · primary version | Target | Measured | Result |
| --- | ---: | ---: | ---: |
| Strict / 100 | ≥ 30 | 23.3 | Missed |
| Harmful / 100 | ≤ 15 | 26.0 | Missed |
| Neighbors lost / 100 | ≤ 20 | 48.7 | Missed |
| Intervention rank correlation | ≥ 0.70 | 0.537 | Missed |
| Strict AUROC | ≥ 0.80 | 0.547 | Missed |
| Harm AUROC | ≥ 0.80 | 0.541 | Missed |
| Final change rank | ≥ 0.60 | 0.504 | Missed |
| zsRE strict / 100 | ≥ 20 | 0.0 | Missed |
| G minus H strict | 95% lower bound > 0 | -2.3 [-6.7, +2.2] | Missed |

![Phase 73 · Do the changes carry over to generated answers? · 1](figures/73-1.png)

Source: master notebook, cells 295–296 (one-based). [Date provenance](README.md#dates).
