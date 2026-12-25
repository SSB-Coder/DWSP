# Performance and cooling checks

[All phases](README.md) · Between Milestones 6 and 7

**Qwen scoring.** The short path saved 21.7% of active time across 12 CounterFact panels (132.7 → 103.9 seconds). It was faster in 12/12 pairs. All 8,856 answer margins, edit summaries and 480 outcome classifications matched exactly. Every baseline returned after rollback.

| Comparison | Active seconds, reference → candidate | Active time saved | Elapsed seconds, including cooling |
|---|---:|---:|---:|
| Screen · short | 67.17 → 52.89 | 21.3% | 91.91 → 69.24 |
| Screen · short + replay | 67.17 → 53.40 | 20.5% | 91.91 → 64.23 |
| Confirmation · short | 65.56 → 50.99 | 22.2% | 114.92 → 93.71 |
| Training · 2101 | 11.45 → 11.28 | 1.5% | 11.45 → 11.28 |
| Training · 2111 | 11.51 → 11.34 | 1.4% | 11.51 → 11.34 |

**What was timed.** The first six training subjects screened three paths in balanced order. The next six used alternating order to confirm the short path. Each panel includes setup, baseline, 40 temporary edits, scoring and rollback verification. Each score includes the original prompt, a paraphrase, eight neighbors and eight CounterFact+ prompts. The edits are reproducible test controls on real Qwen weights. This measures runtime and equivalence only. It gives no new estimate of d1 accuracy. Loading and shared feature extraction are excluded. Active time subtracts recorded guard pauses. Cooling can fall unevenly across methods. Across all paths the guard paused the screening job for 51.9 seconds and the confirmation job for 92.1 seconds. CUDA replay added setup cost and gave no additional active-time saving on the six screening panels.

**Training.** For d1 variants E, G and M we compared six paired runs per seed on training traces. Each pair included four warmup steps and 40 timed steps including replay setup. All 528 loss pairs and 12 final parameter hashes matched. Replay saved 1.5% (22.96 → 22.63 seconds). An initial capture failed on CPU indices. A second attempt failed the warmup match. For M on batch type 1, that attempt also showed 204,470 differing parameters with a maximum absolute difference of 0.00003073. These two failures were observed on the console. Their receipts record only the exit status and resources. The completed pairs use GPU indices for replay and deterministic operations on both sides. This comparison covers three batch types and does not establish equivalence to historical training. Keep the existing training procedure.

**What this could save.** Milestone 6 logged about 626 minutes including interrupted work. Its three fitting stages took 280 minutes including feedback, proposals and retention checks. The guard recorded a paused worker in 132 of 151 periodic fitting samples. The samples cannot give exact cooling time. CounterFact and zsRE evaluation together took 203 minutes. At the measured average saving of 2.40 seconds per panel, 400 comparable CounterFact panels would save about 16 active minutes. This projection excludes extra controls, cooling, other tasks and future verification overhead.

**Use limits.** Tested prompt widths were 17–27 tokens. The candidate reuses attention masks and skips unused state calculations on one short, stateless chunk. Keep it opt-in for the tested implementation (Qwen module SHA-256 `aac2a1bcca88829afc6dbdf83f97155ebf64d800ee9d703af3802a9aebcfcd18`). Before expanding coverage, compare baseline, edited and restored scores with the original implementation on new batch shapes. Fall back on any mismatch. Keep all seeds, control edits and benchmarks.

**Resources.** RTX 3050 Laptop, PyTorch 2.14.1+cu130. Peak job RAM 3.66 GiB under 5 GiB with job swap disabled. Maximum sampled GPU temperature 79 °C, with resume at 69 °C. Peak PyTorch allocation in measured comparisons 3,834 MiB. Sampled worker disk writes were zero. The pilot and both failed attempts are excluded from timings.

**Run evidence** · confirm · pilot · score · train.failed-1797604654 · train.failed-1797604753 · train · traincheck

Guard · Experiment · Scoring · Training · Verification · Milestone 6 log

![Audit 1](figures/audit-1.png)

**Qwen confirmation.** F (Adaptive + short) took 11.4% less time overall, including recovery. Time saved in the two comparisons was +16.5% and +5.6%. Guard pauses accounted for 31.2 s with A and 21.1 s with F. Work samples above 75°C changed from 26.3% to 26.9%. Keep the reference schedule for now.

**d1 confirmation.** B (95% pace) took 4.4% more time overall, including recovery. Time saved in the two comparisons was -9.9% and +0.4%. Guard pauses accounted for 5.0 s with A and 10.1 s with B. Work samples above 75°C changed from 40.0% to 45.4%. Keep the reference schedule for now.

**Interpretation.** Qwen completed both longer trials sooner. Its share of work samples above 75°C rose slightly. This small difference does not establish that either schedule runs cooler. The combined schedule changes both the scorer and the pacing. In screening, adaptive pacing alone took longer than A. The results do not isolate a speed benefit from adaptive pacing.

**Question.** Can the same hardware complete the same work sooner while spending less time hot? Each trial starts at or below 69°C. The primary measure includes work, pacing, any enforced stops and the wait to return to 68°C or below. Model loading, data preparation between rounds and initial warmup are excluded. The first trial can start cooler. The second round reverses the run order.

**Schedules.** A runs at normal speed until the shared slowdown. B, C and D add short waits after units of work to target 95%, 90% and 80% active time. The percentages describe pacing. The GPU power settings stay unchanged. E starts easing off above 70°C. F uses the same adaptive pacing with the previously tested short CounterFact scorer. For training, F repeats E because Qwen is unloaded. All schedules reduce work at 73°C. A separate guard suspends the worker at 78°C to leave a margin below 79°C and resumes at 69°C. A sensor error aborts the job.

**Selection.** We ranked the alternatives by total time across the two screening rounds, averaging E and F for training. The fastest alternative in each workload faced A in two longer rounds, with the order reversed. The audit uses a practical threshold of over 5% time saved in each round, no extra enforced stops and no increase in the fraction of work samples above 75°C. This descriptive test cannot predict whole-milestone runtime or long-term hardware wear. A is a protected reference. The previous unrestricted schedule was excluded so that every trial would start slowing at 73°C.

### Screening · Qwen

| Strategy | Work s | Recovery s | Total s | Edits/min | GPU °C mean / peak | Above 75°C | GPU use | Stops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · Reference | 36.0 | 5.9 | 41.9 | 91.6 | 70.4 / 77 | 28.0% | 69% | 0 |
| B · 95% pace | 36.9 | 5.9 | 42.8 | 89.7 | 74.3 / 76 | 18.3% | 70% | 0 |
| C · 90% pace | 37.8 | 4.7 | 42.5 | 90.3 | 72.0 / 77 | 21.4% | 67% | 0 |
| D · 80% pace | 37.3 | 6.3 | 43.6 | 88.0 | 74.0 / 76 | 13.6% | 68% | 0 |
| E · Adaptive | 42.0 | 5.6 | 47.6 | 80.6 | 73.1 / 76 | 12.7% | 58% | 0 |
| F · Adaptive + short | 32.0 | 5.4 | 37.5 | 102.5 | 72.8 / 76 | 14.4% | 64% | 0 |

### Screening · d1-Omni

| Strategy | Work s | Recovery s | Total s | Steps/min | GPU °C mean / peak | Above 75°C | GPU use | Stops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · Reference | 20.3 | 10.3 | 30.5 | 518.7 | 74.8 / 77 | 34.8% | 60% | 0 |
| B · 95% pace | 21.5 | 12.4 | 34.0 | 466.3 | 75.1 / 77 | 43.3% | 56% | 0 |
| C · 90% pace | 22.0 | 12.1 | 34.1 | 464.4 | 75.2 / 77 | 51.0% | 54% | 0 |
| D · 80% pace | 21.8 | 12.4 | 34.2 | 462.8 | 75.0 / 77 | 36.4% | 55% | 0 |
| E · Adaptive | 24.8 | 11.2 | 36.0 | 439.8 | 74.7 / 76 | 19.5% | 48% | 0 |
| F · Adaptive repeat | 24.9 | 12.3 | 37.1 | 426.7 | 74.6 / 76 | 21.1% | 48% | 0 |

Rates include recovery and all trial tasks. Temperatures, utilization and the share above 75°C use work samples only. The guard checks more frequently than the saved trace. Work includes enforced pauses. Recovery measures additional cooling after work ends.

![Audit 2](figures/audit-2.png)

### Longer trials · Qwen

| Strategy | Work s | Recovery s | Total s | Edits/min | GPU °C mean / peak | Above 75°C | GPU use | Stops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · Reference | 113.1 | 23.4 | 136.5 | 56.2 | 73.8 / 78 | 26.3% | 37% | 5 |
| F · Adaptive + short | 99.0 | 22.0 | 120.9 | 63.5 | 74.0 / 78 | 26.9% | 34% | 3 |

### Longer trials · d1-Omni

| Strategy | Work s | Recovery s | Total s | Steps/min | GPU °C mean / peak | Above 75°C | GPU use | Stops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · Reference | 49.7 | 15.3 | 65.0 | 487.6 | 74.9 / 78 | 40.0% | 50% | 1 |
| B · 95% pace | 57.9 | 9.9 | 67.8 | 466.9 | 74.8 / 78 | 45.4% | 41% | 2 |

**Equivalence.** Against each round’s reference, Qwen matched 8,280 margins across 448 paired edits plus baselines, 336 MMLU-Pro choices and 12 graph and activation checksums. All rollback checks passed. The deterministic training pairs matched 1,848 losses and 42 final parameter hashes. Counts include repeated comparisons on shared inputs and exclude the pilot. The compact receipts retain score and weight-change hashes, individual answer choices, training losses and final parameter hashes.

**Resource record.** The seven completed jobs took 15.4 minutes including startup and warmup, excluding the interrupted attempt. Measured trials started between 53 and 68°C. The highest guard reading was 78°C. There were 11 enforced stops lasting 67.4 seconds in total. Peak job RAM was 4.19 GiB under a 5 GiB cap with swap disabled. Peak PyTorch allocation was 3,840 MiB. The sampled worker write counter reached 0 bytes summed across jobs, excluding the receipts and publication. Sensor readings are sampled, so brief excursions can be missed. The GPU reported 312 W while idle against a reported 60 W limit. Power samples are retained for inspection. Energy comparisons are omitted.

**Interrupted attempt.** The original training session received a termination signal after 11 of 12 trials printed results. It also reported temporary CUDA allocation failures. The cause of termination is unknown. Its unsaved measurements are excluded. Both screening rounds were rerun as separate jobs with three fits per strategy, earlier cache reclamation and release of unused CUDA allocations between fits. Both longer rounds kept these memory controls. The completed training trials recorded 0 allocator retries, zero out-of-memory errors and at most 2,126 MiB reserved by PyTorch. The same settings apply to the reference and candidate in each comparison.

**Scope.** The RTX 3050 Laptop GPU ran Qwen3.5-2B and d1-Omni head training separately. Each Qwen round extracted activations, down-projection group similarities and intervention effects, then compared 18 CounterFact margins per score and checked 14 MMLU-Pro questions before and after an edit. The questions came from the recorded Milestone 6 evaluation. The four CounterFact requests came from the training split. Their padded prompt widths were 22–31 tokens. The reproducible edit controls test execution speed and consistency, with no new model-quality claim. The d1 rounds used M, E and G on saved training traces with matched deterministic seeds. Each longer training round uses six fits instead of three, with fresh seeds relative to screening. These are short trials. Run order, initial heat and background activity can influence their results.

**Receipts** · pilot · qwen · retest0 · retest1 · train0 · train1 · verify · Interrupted attempt

Monitor · Qwen workloads · Training monitor · Training · Checks and plots · Benchmark IDs

![Audit 3](figures/audit-3.png)