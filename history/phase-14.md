[All phases](README.md) · Milestone 1 · Phase 14

# Damage prediction

**Learning to anticipate losses**

Training used 80 subjects and validation used 12. The test comprised 48 new subjects and 288 proposals. The side-effect score separated damaging from harmless proposals with AUROC 0.674. Its benefit score was near chance at 0.499.

At 24 edits per system, strict successes moved from 5 to 6 and individual losses fell from 44 to 31. Both estimates were imprecise. With its own cutoff, the new policy chose 19 edits and achieved four strict successes.

*Historical record. Labels and evaluation panels can change between milestones.*

# Pre-edit damage prediction on Qwen3.5-2B-Base

At 24 edits each, retraining reduced previously correct answers lost from 44 to 31. Strict successes rose from five to six. Both differences have wide uncertainty intervals. When allowed to skip freely, the new controller made 19 edits and had four strict successes. The previous controller made 28 edits and had seven. The damage forecasts ranked risky proposals above safe ones more often than chance. The benefit forecasts were close to chance.

The native d1-Omni-600M scorer learned two yes/no questions per proposal on 80 prior subjects. Another 12 subjects determined the checkpoint and decision threshold. The fresh evaluation used 48 subjects and six proposals each. All decisions were saved before test edits.

The controller ranks proposals by estimated benefit multiplied by one minus estimated damage risk. The matched comparison takes the highest-ranked 24 subjects for each policy. The threshold comparison uses each policy’s own decision rule. Each edit starts from original Qwen weights and is rolled back.

## CounterFact results

A strict success requires the requested answer to win on the original prompt, a change to that answer on the reserved rephrasing, and preservation of every previously correct answer among eight reserved neighbors. A harmful edit loses at least one such answer. Accuracy counts all reserved prompts, including skipped cases.

| Policy | Edits | Strict successes | Harmful edits | Lost answers | Rewrite | Hidden rephrasing | Hidden neighbors |
|---|---:|---:|---:|---:|---:|---:|---:|
| original | 0 | 0 | 0 | 0 | 0.0% | 10.4% | 89.6% |
| previous natural | 28 | 7 | 17 | 50 | 56.2% | 50.0% | 76.6% |
| previous matched | 24 | 5 | 15 | 44 | 47.9% | 43.8% | 78.1% |
| locality natural | 19 | 4 | 11 | 25 | 37.5% | 37.5% | 83.1% |
| locality matched | 24 | 6 | 14 | 31 | 47.9% | 43.8% | 81.5% |

The full-prompt CounterFact preference scores below include one rephrasing and two neighbors used to prepare the proposals. The held-out measures above are the main test of generalization.

| Policy | Both rephrasings | All ten neighbors | Harmonic mean with rewrite |
|---|---:|---:|---:|
| original | 12.5% | 90.2% | 0.0% |
| previous natural | 54.2% | 79.8% | 61.5% |
| previous matched | 47.9% | 81.0% | 55.5% |
| locality natural | 40.6% | 85.0% | 47.6% |
| locality matched | 47.9% | 83.8% | 55.9% |

## Prediction quality

AUROC measures how well the controller ranks positive examples above negative ones. A value of 0.5 indicates chance ranking. Lower Brier error means better probability estimates.

| Outcome | Positives | AUROC | Brier error | Constant training-rate error |
|---|---:|---:|---:|---:|
| benefit | 191/288 | 0.499 | 0.231 | 0.225 |
| risk | 198/288 | 0.674 | 0.201 | 0.217 |

The 95% interval for risk AUROC was 0.579 to 0.767 from 5,000 bootstrap draws of whole subjects.

The 95% interval for benefit AUROC was 0.400 to 0.600 from 5,000 bootstrap draws of whole subjects.

## Same-subject comparison

These exploratory comparisons hold the chosen subject set fixed and switch which controller selects the layer and strength. The main comparison above allows both decisions to change.

| Subjects chosen by | Proposal chosen by | Strict successes | Harmful edits | Lost answers |
|---|---|---:|---:|---:|
| Previous d1-Omni | Previous d1-Omni | 5 | 15 | 44 |
| Previous d1-Omni | Retrained d1-Omni | 5 | 15 | 30 |
| Retrained d1-Omni | Previous d1-Omni | 8 | 14 | 44 |
| Retrained d1-Omni | Retrained d1-Omni | 6 | 14 | 31 |

The paired 95% bootstrap interval for the change in strict new fact was -4 to +5 using 5,000 subject resamples with matched budgets.

The paired 95% bootstrap interval for the change in blind neighbors lost was -36 to +12 using 5,000 subject resamples with matched budgets.

## Independent replay

Reapplied 50 distinct selected updates on a fresh Qwen load. Maximum margin difference was 0.

## General benchmarks

BoolQ uses every labeled development item with the passage as context and the question as a yes/no decision. This is a local input format. Liquid AI describes its own setup as internal.

| Native scorer | Correct out of 3,270 | Accuracy |
|---|---:|---:|
| base | 2409 | 73.67% |
| previous | 2215 | 67.74% |
| locality | 2246 | 68.69% |

MMLU-Pro uses ten test items per subject and zero-shot answer-letter scoring. This uses Qwen Base. The published Qwen3.5-2B result uses the post-trained model. The same 140 questions are scored for each individual edit. Repeated answers are dependent.

Unedited Qwen scored 53/140.

| Policy | Mean accuracy per edit | Correct to incorrect | Incorrect to correct |
|---|---:|---:|---:|
| previous | 36.90% | 39 | 7 |
| locality | 36.79% | 41 | 5 |

## Sources

CounterFact scoring · BoolQ · Liquid AI · MMLU-Pro · Qwen Base

![Phase 14 · Damage prediction · 1](figures/14-1.png)

![Phase 14 · Damage prediction · 2](figures/14-2.png)

![Phase 14 · Damage prediction · 3](figures/14-3.png)

Source: master notebook, cells 71–79 (one-based). [Date provenance](README.md#dates).
