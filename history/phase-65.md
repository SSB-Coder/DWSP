[All phases](README.md) · Milestone 6 · Phase 65

# Do edits transfer and preserve other skills?

M achieved 0.0 strict zsRE successes per 100 selected edits. On the 50 generated CounterFact paraphrases it had 2 answer hits. On MQuAKE it had 0 hits across 150 follow-up questions. These tests use first-seed generations on shared subjects. They measure something different from ranking the requested answer over one alternative.

Each version selects 100 of 200 fresh zsRE questions. A strict success requires complete teacher-forced source and newly complete hidden rephrase tokens, preserving previously correct locality tokens. The first answer is the target. On 20 audited questions the three batched scores agreed with individual scores on 20 cases and the source agreed with an independent token check on 20. Of 40 unedited raw responses, 39 began with a newline. Immediate token accuracy is sensitive to that formatting.

The direct rank-one version L was the only controller with selected strict zsRE successes. All three came from seed 2111 and layer 19. They averaged one success per 100 across the three seeds. A post-hoc check reloaded those three edits and generated source and rephrase responses one at a time. Both responses began with the requested answer in 3 of the three cases. All three edits replayed exactly, but the answer was repeated until the 12-token limit on both wordings in every case. These are token-level hits with repetitive output. This check was selected after seeing the scores. It cannot estimate overall performance. Full outputs

The prespecified CounterFact and MQuAKE generation checks and extra zsRE format checks use up to 12 tokens at seed 2101. An answer must start with the requested text or accepted alias after whitespace. The extra QA format check uses the same 20 zsRE subjects. MQuAKE has one requested rewrite per case and three follow-ups. MMLU-Pro repeats 140 fresh questions across three independent edits and counts 420 responses. BoolQ checks the decision heads on all 3,270 reused validation items. C bypasses d1. We reproduced 84 of 84 sampled edits exactly after reloading Qwen.

These are study-specific evaluations on filtered benchmark samples, with full BoolQ validation. They are separate from official leaderboard scores.

*Historical record. Labels and evaluation panels can change between milestones.*

### zsRE, 100 selected per version

| Version | Edits | Strict | Harmful | Lost | Source | Rephrase | Locality | Hidden first token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · M4 activations | 100.0 | 0.0 | 1.7 | 1.7 | 31.7% | 31.0% | 32.7% | 0.0% |
| B · M5 graph d1 | 100.0 | 0.0 | 2.7 | 2.7 | 30.8% | 30.4% | 32.6% | 0.0% |
| C · Fixed layer zero | 100.0 | 0.0 | 3.0 | 3.0 | 30.2% | 30.5% | 32.7% | 0.0% |
| D · M5 graph random | 100.0 | 0.0 | 2.0 | 2.0 | 31.1% | 31.0% | 32.7% | 0.0% |
| E · Expanded d1 | 100.0 | 0.0 | 2.3 | 2.3 | 31.9% | 31.8% | 32.6% | 0.0% |
| F · Expanded random | 100.0 | 0.0 | 2.7 | 2.7 | 31.2% | 31.4% | 32.6% | 0.0% |
| G · Full d1 head | 100.0 | 0.0 | 2.0 | 2.0 | 31.5% | 31.4% | 32.7% | 0.0% |
| H · Full random head | 100.0 | 0.0 | 1.0 | 1.0 | 31.1% | 30.5% | 32.8% | 0.0% |
| I · Dynamic graph | 100.0 | 0.0 | 1.7 | 1.7 | 31.8% | 31.3% | 32.7% | 0.0% |
| J · Outcome prediction | 100.0 | 0.0 | 1.0 | 1.0 | 31.9% | 32.2% | 32.8% | 0.0% |
| K · Sparse groups | 100.0 | 0.0 | 1.3 | 1.3 | 31.8% | 31.4% | 32.8% | 0.0% |
| L · Direct rank one | 100.0 | 1.0 | 1.0 | 1.0 | 27.8% | 28.5% | 32.8% | 1.8% |
| M · Combined d1 | 100.0 | 0.0 | 0.7 | 0.7 | 31.9% | 31.5% | 32.9% | 0.0% |
| N · Combined random | 100.0 | 0.0 | 1.7 | 1.7 | 31.0% | 30.3% | 32.7% | 0.0% |

### Exploratory replays of all selected strict zsRE hits

| Run | Case | Layer | Target | Exact replay | New source response | New rephrase response | Both start with target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L2111 | 11364 | 19 | admiral | True | admiral admiral admiral admiral admiral admiral | admiral admiral admiral admiral admiral admiral | True |
| L2111 | 1847 | 19 | Greenville | True | Greenville Greenville Greenville Greenville Greenville Greenville Greenville Greenville Greenville Greenville Greenville Greenville | Greenville Greenville Greenville Greenville Greenville Greenville Greenville Greenville Greenville Greenville Greenville Greenville | True |
| L2111 | 14391 | 19 | Kingston | True | Kingston Kingston Kingston Kingston Kingston Kingston Kingston Kingston Kingston Kingston Kingston Kingston | Kingston Kingston Kingston Kingston Kingston Kingston Kingston Kingston Kingston Kingston Kingston Kingston | True |

### Generated answer hits

| Version | CF / 50 | Rephrase | MQuAKE edit / 50 | Any follow-up | Follow-ups / 150 | zsRE / 20 | Rephrase | QA format | QA rephrase |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A · M4 activations | 4 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| B · M5 graph d1 | 3 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| C · Fixed layer zero | 3 | 2 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| D · M5 graph random | 3 | 3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| E · Expanded d1 | 4 | 3 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| F · Expanded random | 5 | 2 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| G · Full d1 head | 3 | 2 | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| H · Full random head | 9 | 5 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| I · Dynamic graph | 4 | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| J · Outcome prediction | 5 | 4 | 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| K · Sparse groups | 7 | 6 | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| L · Direct rank one | 1 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| M · Combined d1 | 4 | 2 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| N · Combined random | 9 | 5 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |

| Version | MMLU-Pro / 420 | Δ pp | Lost | Gained | Unique losses | BoolQ / 3270 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 147 | +0.00 | 0 | 0 | 0 | 2409 |
| A · M4 activations | 145 | -0.48 | 5 | 3 | 3 | 2428 |
| B · M5 graph d1 | 145 | -0.48 | 5 | 3 | 3 | 2406 |
| C · Fixed layer zero | 139 | -1.90 | 11 | 3 | 5 | N/A |
| D · M5 graph random | 141 | -1.43 | 7 | 1 | 5 | 2074 |
| E · Expanded d1 | 141 | -1.43 | 7 | 1 | 4 | 2424 |
| F · Expanded random | 143 | -0.95 | 7 | 3 | 4 | 2048 |
| G · Full d1 head | 144 | -0.71 | 5 | 2 | 3 | 2408 |
| H · Full random head | 144 | -0.71 | 6 | 3 | 4 | 2065 |
| I · Dynamic graph | 145 | -0.48 | 4 | 2 | 3 | 2425 |
| J · Outcome prediction | 149 | +0.48 | 4 | 6 | 3 | 2402 |
| K · Sparse groups | 149 | +0.48 | 6 | 8 | 4 | 2392 |
| L · Direct rank one | 140 | -1.67 | 7 | 0 | 5 | 2329 |
| M · Combined d1 | 143 | -0.95 | 7 | 3 | 5 | 2372 |
| N · Combined random | 145 | -0.48 | 4 | 2 | 3 | 1938 |

| M · primary version | Target | Measured | Result |
| --- | ---: | ---: | ---: |
| Strict / 100 | ≥ 30 | 23.0 | Missed |
| Harmful / 100 | ≤ 15 | 24.2 | Missed |
| Neighbors lost / 100 | ≤ 20 | 44.2 | Missed |
| Intervention rank correlation | ≥ 0.70 | 0.520 | Missed |
| Strict AUROC | ≥ 0.80 | 0.580 | Missed |
| Harm AUROC | ≥ 0.80 | 0.652 | Missed |
| Final change rank | ≥ 0.60 | 0.244 | Missed |
| zsRE strict / 100 | ≥ 20 | 0.0 | Missed |
| M minus N strict | 95% lower bound > 0 | 0.0 [-4.8, +4.8] | Missed |

![Phase 65 · Do edits transfer and preserve other skills? · 1](figures/65-1.png)

Source: master notebook, cells 266–267 (one-based). [Date provenance](README.md#dates).
