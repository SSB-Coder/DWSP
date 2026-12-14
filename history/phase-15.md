[All phases](README.md) · Milestone 1 · Phase 15

# Benefit prediction

**Predicting benefit alongside damage**

Four policy designs and a refit of A were compared on 200 new CounterFact subjects. Development used 400 training subjects, including 140 from earlier work, and 80 for validation. The project recorded 4,080 six-option proposals across these splits and evaluated each fitted version across three seeds. B added evidence about predicted gains, C separated rewrite and damage targets, and D trained by comparing proposals in pairs.

At 100 edits, frozen A achieved 35 strict successes and lost 89 neighboring answers. D achieved 38 and lost 55. The paired 95% interval for the change in strict count was −7 to +15. The loss difference was clearer at −59 to −10. B had the strongest benefit ranking with AUROC 0.715. The replay reproduced 282 edits. D skipped all 40 zsRE cases at its own threshold.

*Historical record. Labels and evaluation panels can change between milestones.*

# Phase 15 · Predicting weight-edit effects before applying them

Qwen3.5-2B-Base and d1-Omni-600M on the RTX 3050. Each candidate is a temporary rank-one update. The controller uses summaries of unmodified activations, gradients and proposed changes. No measured test edit outcomes enter its decisions. Each edit starts from restored Qwen weights.

The study used 400 training subjects including 140 prior subjects, 80 validation subjects and 200 new CounterFact subjects. Six proposals per subject yield 4,080 labeled candidates. The second paraphrase and eight neighboring prompts were reserved for scoring. Both the matched and freely chosen decisions were locked before evaluating test edits.

A uses the frozen Phase 14 scorer. A refit repeats its two-question approach on the expanded training set. B adds estimated target gains and treats an already-correct paraphrase as a win when it stays correct. C adds separate original, paraphrase and severity targets. D adds within-subject pairwise ranking. All fitted variants train the existing scoring head on three seeds. A validation score selects the checkpoint.

A strict success favors the requested answer over the old one on the original and flips the hidden wording without losing a previously correct nearby answer. A joint success also allows an already-correct hidden wording. Harm means at least one nearby answer was lost. Each nearby accuracy includes all 1,600 hidden prompts, including skipped subjects.

## Main findings

**D lost fewer nearby answers.** It lost 55 compared with 89 for A at the same 100-edit budget. Strict successes rose from 35 to 38. The paired 95% interval for that difference runs from -7 to +15, so the evidence for more successes is inconclusive. Intervals are per comparison, without a multiple-comparison correction.

**B predicted effectiveness best** (AUROC 0.715). It had 4 strict successes in 20 zsRE edits. D had none and skipped all 40 at its own cutoff. Specialized scoring heads lost accuracy on BoolQ, and no version met every study target. The original checkpoints remain unchanged.

## How to read the results

CounterFact compares the requested answer with the old answer using mean log probability per token. A win does not guarantee the model would generate the requested text freely. In the fixed-budget comparison, each controller chooses its own 100 subjects. The same-subject comparison isolates which proposal it chose.

One subject (4193) tied at screening and slightly favored the requested answer (+0.0625) when evaluated in a batch. All policies skipped this case under both selection rules. Before and after measurements use the same evaluation batches. Replay checks repeatability on the same subjects. They do not increase the test sample size.

## 100 edits each

| Model | Edits | Strict | Joint | Harmful | Answers lost | Nearby accuracy | CounterFact+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · frozen | 100 | 35 | 40 | 40 | 89 | 83.0% | 49.3% |
| A · refit | 100 | 37 | 42 | 36 | 69 | 84.1% | 51.1% |
| B · evidence | 100 | 38 | 40 | 36 | 63 | 84.5% | 49.2% |
| C · joint | 100 | 38 | 39 | 39 | 57 | 84.9% | 49.8% |
| D · pairwise | 100 | 38 | 39 | 36 | 55 | 85.0% | 49.8% |

## Validation thresholds

| Model | Edits | Strict | Joint | Harmful | Answers lost | Nearby accuracy | CounterFact+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · frozen | 90 | 30 | 35 | 36 | 80 | 83.6% | 51.5% |
| A · refit | 106 | 37 | 43 | 41 | 75 | 83.8% | 50.7% |
| B · evidence | 100 | 38 | 40 | 36 | 63 | 84.5% | 49.2% |
| C · joint | 115 | 42 | 43 | 47 | 75 | 83.8% | 47.8% |
| D · pairwise | 102 | 39 | 40 | 36 | 55 | 85.0% | 49.3% |

## Same 100 subjects selected by A

| Model | Edits | Strict | Joint | Harmful | Answers lost | Nearby accuracy | CounterFact+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · frozen | 100 | 35 | 40 | 40 | 89 | 83.0% | 49.3% |
| A · refit | 100 | 40 | 45 | 34 | 65 | 84.4% | 50.4% |
| B · evidence | 100 | 43 | 48 | 34 | 63 | 84.5% | 50.5% |
| C · joint | 100 | 43 | 48 | 37 | 72 | 83.9% | 50.3% |
| D · pairwise | 100 | 43 | 48 | 33 | 63 | 84.5% | 50.2% |

## Forecasts before editing

AUROC measures ranking across all 1,200 proposals. Chance is 0.50. The 95% intervals use 5,000 subject-level draws. All policies are scored against the same post-edit target on both wordings. A learned a stricter flip target. The safety and effectiveness goals were set before training.

| Model | Benefit AUROC | Damage AUROC | Change in strict successes vs A, 95% interval | Change in answers lost vs A, 95% interval |
|---|---:|---:|---:|---:|
| A · frozen | 0.590 | 0.765 | +0 to +0 | +0 to +0 |
| A · refit | 0.649 | 0.796 | -8 to +10 | -46 to +6 |
| B · evidence | 0.715 | 0.781 | -8 to +15 | -54 to +1 |
| C · joint | 0.692 | 0.672 | -9 to +15 | -56 to -3 |
| D · pairwise | 0.684 | 0.784 | -7 to +15 | -59 to -10 |

## Benchmark checks

Unmodified Qwen scored 88.4% on hidden neighbors and 61.9% on CounterFact+. At least one strict candidate existed for 107/200 subjects. Independent replay checked 282 distinct selected case and edit combinations. Maximum answer-margin difference was 0.

BoolQ uses the complete labeled development split with the passage as context and the question as a native yes/no decision. MMLU-Pro uses a fixed 140-question zero-shot letter-scoring sample across 14 categories for ten seeded individual edits per controller. These local formats differ from vendor evaluations. The installed Qwen checkpoint is Base. zsRE uses 40 independent subjects and a 20-edit budget. It fits only the published source question, uses its supplied prediction or alternative as foil, repeats the source margin in the second input slot and reserves the rephrase and locality answer for token scoring.

| Scorer | BoolQ | MMLU-Pro | zsRE rewrite | zsRE rephrase | zsRE locality | zsRE strict |
|---|---:|---:|---:|---:|---:|---:|
| Unmodified | 73.67% | 37.86% | 25.9% | 23.8% | 33.2% | 0 |
| A · frozen | 68.69% | 37.14% | 48.7% | 38.0% | 32.4% | 2 |
| A · refit | 68.59% | 37.00% | 39.4% | 32.7% | 33.1% | 1 |
| B · evidence | 63.67% | 36.57% | 48.2% | 39.3% | 31.9% | 4 |
| C · joint | 48.53% | 37.07% | 38.7% | 28.8% | 32.6% | 1 |
| D · pairwise | 47.80% | 36.79% | 35.5% | 29.1% | 32.6% | 0 |

## zsRE with each controller’s own cutoff

The table above compares 20 selected edits each. These results allow each controller to skip freely.

| Scorer | Edits out of 40 | Strict successes | Rephrase | Locality |
|---|---:|---:|---:|---:|
| A · frozen | 4 | 2 | 31.9% | 32.4% |
| A · refit | 7 | 1 | 26.8% | 33.2% |
| B · evidence | 10 | 3 | 33.2% | 33.1% |
| C · joint | 3 | 0 | 23.8% | 33.2% |
| D · pairwise | 0 | 0 | 23.8% | 33.2% |

## CounterFact prompt-level scores

Both rephrasings and all ten neighbors include the visible examples used to fit each candidate. The first tables use only hidden neighbors. The harmonic mean combines rewrite, both rephrasings, and all neighbors. CounterFact+ KL is the mean next-token divergence in nats on reserved prefixed prompts.

| Model | Rewrite | Hidden rephrasing | Both rephrasings | All neighbors | Harmonic mean | CounterFact+ KL |
|---|---:|---:|---:|---:|---:|---:|
| Unmodified | 0.5% | 9.5% | 9.0% | 88.0% | 1.4% | 0.000 |
| A · frozen | 45.5% | 45.0% | 46.8% | 83.7% | 54.2% | 0.099 |
| A · refit | 45.5% | 43.0% | 45.2% | 84.6% | 53.7% | 0.085 |
| B · evidence | 44.5% | 41.5% | 46.8% | 84.9% | 53.9% | 0.083 |
| C · joint | 42.5% | 41.5% | 45.2% | 85.2% | 52.3% | 0.077 |
| D · pairwise | 42.5% | 41.5% | 45.5% | 85.2% | 52.4% | 0.080 |

## Prespecified goals at 100 edits

Thresholds are descriptive study targets. The two forecasts are assessed on 1,200 proposals. Repeated proposals from one subject stay together in confidence intervals.

| Model | Benefit ≥ 0.70 | Risk ≥ 0.75 | Strict ≥ 40% | Harm ≤ 35% | Neighbors ≥ 85% |
|---|---:|---:|---:|---:|---:|
| A · frozen | Missed | Met | Missed | Missed | Missed |
| A · refit | Missed | Met | Missed | Missed | Missed |
| B · evidence | Met | Met | Missed | Missed | Missed |
| C · joint | Missed | Missed | Missed | Missed | Missed |
| D · pairwise | Missed | Met | Missed | Missed | Met |

CounterFact and zsRE data · CounterFact scoring · CounterFact+ · BoolQ · MMLU-Pro

### CounterFact

### zsRE

![Phase 15 · Benefit prediction · 1](figures/15-1.png)

![Phase 15 · Benefit prediction · 2](figures/15-2.png)

![Phase 15 · Benefit prediction · 3](figures/15-3.png)

![Phase 15 · Benefit prediction · 4](figures/15-4.png)

![Phase 15 · Benefit prediction · 5](figures/15-5.png)

![Phase 15 · Benefit prediction · 6](figures/15-6.png)

Source: master notebook, cells 80–93 (one-based). [Date provenance](README.md#dates).
