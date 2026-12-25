# How the experiment evolved

[Study guide](../README.md) · [Performance and thermal audits](audits.md)

These are extracts from the archived lab notebook. Read the phase-specific definitions before comparing results. A letter such as F can refer to different experiments. The final five-pair study is documented separately in the [paper](../paper.pdf) and [replay](../replay/README.md).

## Dates

This is a retrospective import on 25 December 2026. There was no original Git history. Each phase has a narrative commit and an evidence commit. Both author and committer dates on phase commits were reconstructed from the records below. Each pair shares one evidence timestamp. The original Git import took place on 25 December 2026 between 16:39:43 and 16:39:46 IST. Phases 1–15 use the last Jupyter idle timestamp within the phase. Phase 16 uses its final successful verification event. Later phases share their milestone’s last successful worker event because no individual completion clock was recorded. These times do not date the writing of the public summaries. New packaging and analysis exports use their import dates.

Master notebook SHA-256: **7a2a0084f8b4d70139e51a85c0d60f4a879c8a49d9ca995ddc08245646ae1baa**

## 1. First edits

We started with planted faults and later used CounterFact requests. The controller initially skipped all 12 pilot requests. By phase 17 it chose the layer and update controls.

| Phase | Saved time (IST) | Source |
|---|---|---|
| [01 · First pilot](phase-01.md) | 2026-12-13 19:36:44 | last saved Jupyter execution |
| [02 · Ranked evidence](phase-02.md) | 2026-12-13 19:41:22 | last saved Jupyter execution |
| [03 · Causal evidence](phase-03.md) | 2026-12-13 19:42:51 | last saved Jupyter execution |
| [04 · Compact prompts](phase-04.md) | 2026-12-13 19:47:53 | last saved Jupyter execution |
| [05 · Measured effects](phase-05.md) | 2026-12-13 19:50:38 | last saved Jupyter execution |
| [06 · Repair data](phase-06.md) | 2026-12-13 20:22:19 | last saved Jupyter execution |
| [07 · First training](phase-07.md) | 2026-12-13 20:22:54 | last saved Jupyter execution |
| [08 · Varied data](phase-08.md) | 2026-12-13 22:20:53 | last saved Jupyter execution |
| [09 · Retraining](phase-09.md) | 2026-12-13 22:21:48 | last saved Jupyter execution |
| [10 · CounterFact data](phase-10.md) | 2026-12-13 22:38:49 | last saved Jupyter execution |
| [11 · Probe assistance](phase-11.md) | 2026-12-13 22:39:31 | last saved Jupyter execution |
| [12 · Replay & transfer](phase-12.md) | 2026-12-13 22:41:22 | last saved Jupyter execution |
| [13 · Independent choice](phase-13.md) | 2026-12-13 22:56:26 | last saved Jupyter execution |
| [14 · Damage prediction](phase-14.md) | 2026-12-14 14:37:46 | last saved Jupyter execution |
| [15 · Benefit prediction](phase-15.md) | 2026-12-14 18:16:12 | last saved Jupyter execution |
| [16 · Generated edits](phase-16.md) | 2026-12-14 20:56:32 | phase16 / verify · verified run end |
| [17 · Direct control](phase-17.md) | 2026-12-16 00:15:02 | milestone1 / general · shared run end |
| [18 · Multiple layers](phase-18.md) | 2026-12-16 00:15:02 | milestone1 / general · shared run end |
| [19 · Persistence](phase-19.md) | 2026-12-16 00:15:02 | milestone1 / general · shared run end |

## 2. Transfer and reliability

Offline reward training reduced some losses on neighboring facts. The effect depended on the policy and needed a fresh test.

| Phase | Saved time (IST) | Source |
|---|---|---|
| [20 · Does pretrained d1 contribute?](phase-20.md) | 2026-12-16 14:17:02 | milestone2 / confirm · shared run end |
| [21 · What changes when d1 sees more evidence?](phase-21.md) | 2026-12-16 14:17:02 | milestone2 / confirm · shared run end |
| [22 · Can the controller predict consequences?](phase-22.md) | 2026-12-16 14:17:02 | milestone2 / confirm · shared run end |
| [23 · Where did the controller actually write?](phase-23.md) | 2026-12-16 14:17:02 | milestone2 / confirm · shared run end |
| [24 · Does reinforcement improve the policy?](phase-24.md) | 2026-12-16 14:17:02 | milestone2 / confirm · shared run end |
| [25 · Does the change transfer?](phase-25.md) | 2026-12-16 14:17:02 | milestone2 / confirm · shared run end |
| [26 · How do other editors compare?](phase-26.md) | 2026-12-16 14:17:02 | milestone2 / confirm · shared run end |
| [27 · How much confidence do we have?](phase-27.md) | 2026-12-16 14:17:02 | milestone2 / confirm · shared run end |

## 3. Predicting outcomes

Feedback exposed a tradeoff. A controller could protect more neighbors while succeeding on fewer requests. We began tracking these outcomes separately.

| Phase | Saved time (IST) | Source |
|---|---|---|
| [28 · Where did the earlier controller lose ground?](phase-28.md) | 2026-12-16 18:20:05 | milestone3 / replay3 · shared run end |
| [29 · What changes when strength alone varies?](phase-29.md) | 2026-12-16 18:20:05 | milestone3 / replay3 · shared run end |
| [30 · Does the request influence the decision?](phase-30.md) | 2026-12-16 18:20:05 | milestone3 / replay3 · shared run end |
| [31 · Can d1 forecast a proposed edit?](phase-31.md) | 2026-12-16 18:20:05 | milestone3 / replay3 · shared run end |
| [32 · Learning from successful and harmful actions](phase-32.md) | 2026-12-16 18:20:05 | milestone3 / replay3 · shared run end |
| [33 · What changed after online feedback?](phase-33.md) | 2026-12-16 18:20:05 | milestone3 / replay3 · shared run end |
| [34 · Which controller edited most reliably?](phase-34.md) | 2026-12-16 18:20:05 | milestone3 / replay3 · shared run end |
| [35 · Does the edit transfer beyond the scoring prompt?](phase-35.md) | 2026-12-16 18:20:05 | milestone3 / replay3 · shared run end |

## 4. Reading internal traces

We supplied measurements of Qwen’s intermediate computations. With traces, d1 achieved 13.0 strict successes per 100 selected edits and harmed 30.3. The matched random head achieved 9.7 successes.

| Phase | Saved time (IST) | Source |
|---|---|---|
| [36 · What Qwen does while answering](phase-36.md) | 2026-12-17 19:23:25 | milestone4 / replay4 · shared run end |
| [37 · Predicting the first token from a partial trace](phase-37.md) | 2026-12-17 19:23:25 | milestone4 / replay4 · shared run end |
| [38 · Which parts of the computation matter?](phase-38.md) | 2026-12-17 19:23:25 | milestone4 / replay4 · shared run end |
| [39 · Learning from real changes to the weights](phase-39.md) | 2026-12-17 19:23:25 | milestone4 / replay4 · shared run end |
| [40 · Do decisions depend on the right trace?](phase-40.md) | 2026-12-17 19:23:25 | milestone4 / replay4 · shared run end |
| [41 · What did the controllers change?](phase-41.md) | 2026-12-17 19:23:25 | milestone4 / replay4 · shared run end |
| [42 · Can d1 anticipate success and harm?](phase-42.md) | 2026-12-17 19:23:25 | milestone4 / replay4 · shared run end |
| [43 · Ten versions on fresh CounterFact requests](phase-43.md) | 2026-12-17 19:23:25 | milestone4 / replay4 · shared run end |
| [44 · Which edits survive a change of wording?](phase-44.md) | 2026-12-17 19:23:25 | milestone4 / replay4 · shared run end |
| [45 · General ability, replay and the verdict](phase-45.md) | 2026-12-17 19:23:25 | milestone4 / replay4 · shared run end |

## 5. Mapping weight groups

Six graphs represented relationships among groups of weights. The graph controller achieved 15.7 successes per 100 selected edits, compared with 16.3 for the random head. We could not attribute an advantage to the graph connections.

| Phase | Saved time (IST) | Source |
|---|---|---|
| [46 · How we represented Qwen’s weights](phase-46.md) | 2026-12-18 01:34:42 | milestone5 / replay5 · shared run end |
| [47 · Which groups are close in each graph?](phase-47.md) | 2026-12-18 01:34:42 | milestone5 / replay5 · shared run end |
| [48 · What changed after a group was suppressed?](phase-48.md) | 2026-12-18 01:34:42 | milestone5 / replay5 · shared run end |
| [49 · How the twelve controllers learned](phase-49.md) | 2026-12-18 01:34:42 | milestone5 / replay5 · shared run end |
| [50 · Which weights did the policies edit?](phase-50.md) | 2026-12-18 01:34:42 | milestone5 / replay5 · shared run end |
| [51 · Can the graph predict intervention effects?](phase-51.md) | 2026-12-18 01:34:42 | milestone5 / replay5 · shared run end |
| [52 · Can it predict success and damage?](phase-52.md) | 2026-12-18 01:34:42 | milestone5 / replay5 · shared run end |
| [53 · Twelve versions on unseen CounterFact requests](phase-53.md) | 2026-12-18 01:34:42 | milestone5 / replay5 · shared run end |
| [54 · Does the right wiring matter?](phase-54.md) | 2026-12-18 01:34:42 | milestone5 / replay5 · shared run end |
| [55 · When should the controller abstain?](phase-55.md) | 2026-12-18 01:34:42 | milestone5 / replay5 · shared run end |
| [56 · Do the changes transfer to new questions?](phase-56.md) | 2026-12-18 01:34:42 | milestone5 / replay5 · shared run end |
| [57 · General ability, reproducibility and conclusion](phase-57.md) | 2026-12-18 01:34:42 | milestone5 / replay5 · shared run end |

## 6. Combining signals

With request-specific graphs and intervention feedback, both the pretrained head and its matched random control averaged 23.0 strict successes per 100 selected requests.

| Phase | Saved time (IST) | Source |
|---|---|---|
| [58 · How much of d1 learned?](phase-58.md) | 2026-12-18 19:41:43 | milestone6 / transfer_check6 · shared run end |
| [59 · What changed with query-specific graphs?](phase-59.md) | 2026-12-18 19:41:43 | milestone6 / transfer_check6 · shared run end |
| [60 · What happened in controlled training edits?](phase-60.md) | 2026-12-18 19:41:43 | milestone6 / transfer_check6 · shared run end |
| [61 · Can d1 predict the outcome?](phase-61.md) | 2026-12-18 19:41:43 | milestone6 / transfer_check6 · shared run end |
| [62 · Which weights did each controller change?](phase-62.md) | 2026-12-18 19:41:43 | milestone6 / transfer_check6 · shared run end |
| [63 · Did feedback help on fresh requests?](phase-63.md) | 2026-12-18 19:41:43 | milestone6 / transfer_check6 · shared run end |
| [64 · Fourteen versions at equal coverage](phase-64.md) | 2026-12-18 19:41:43 | milestone6 / transfer_check6 · shared run end |
| [65 · Do edits transfer and preserve other skills?](phase-65.md) | 2026-12-18 19:41:43 | milestone6 / transfer_check6 · shared run end |

## 7. Choosing versus changing

Swapping which controller selected a request and which edited it separated two skills. Selection alone could move the measured success rate.

| Phase | Saved time (IST) | Source |
|---|---|---|
| [66 · Which matters more, selection or editing?](phase-66.md) | 2026-12-19 19:36:16 | milestone7 / transfer_check7 · shared run end |
| [67 · Which Qwen weights actually changed?](phase-67.md) | 2026-12-19 19:36:16 | milestone7 / transfer_check7 · shared run end |
| [68 · Can d1 anticipate success and harm?](phase-68.md) | 2026-12-19 19:36:16 | milestone7 / transfer_check7 · shared run end |
| [69 · What did the controllers learn during training?](phase-69.md) | 2026-12-19 19:36:16 | milestone7 / transfer_check7 · shared run end |
| [70 · Do revisions help when the requests stay fixed?](phase-70.md) | 2026-12-19 19:36:16 | milestone7 / transfer_check7 · shared run end |
| [71 · When would the controllers abstain?](phase-71.md) | 2026-12-19 19:36:16 | milestone7 / transfer_check7 · shared run end |
| [72 · Eight versions at equal coverage](phase-72.md) | 2026-12-19 19:36:16 | milestone7 / transfer_check7 · shared run end |
| [73 · Do the changes carry over to generated answers?](phase-73.md) | 2026-12-19 19:36:16 | milestone7 / transfer_check7 · shared run end |

## 8. Calibrating forecasts

Better probability estimates did not always change which edits the policy made. We checked free answers separately from preference scores.

| Phase | Saved time (IST) | Source |
|---|---|---|
| [74 · What changed when only edit strength varied?](phase-74.md) | 2026-12-20 01:25:02 | milestone8 / transfer_check8 · shared run end |
| [75 · Can d1 learn from generated answers?](phase-75.md) | 2026-12-20 01:25:02 | milestone8 / transfer_check8 · shared run end |
| [76 · Did recalibration fix overconfidence?](phase-76.md) | 2026-12-20 01:25:02 | milestone8 / transfer_check8 · shared run end |
| [77 · What changed inside Qwen?](phase-77.md) | 2026-12-20 01:25:02 | milestone8 / transfer_check8 · shared run end |
| [78 · When did the controllers choose to skip?](phase-78.md) | 2026-12-20 01:25:02 | milestone8 / transfer_check8 · shared run end |
| [79 · Seven controllers at equal coverage](phase-79.md) | 2026-12-20 01:25:02 | milestone8 / transfer_check8 · shared run end |
| [80 · Did Qwen actually give the requested answer?](phase-80.md) | 2026-12-20 01:25:02 | milestone8 / transfer_check8 · shared run end |
| [81 · Did other abilities survive the edit?](phase-81.md) | 2026-12-20 01:25:02 | milestone8 / transfer_check8 · shared run end |

## 9. The original comparison

At 50% coverage on 800 subjects, three training pairs gave F 16.75 and G 14.25 successes per 100 selected requests. The interval for the gap included zero. The revision below evaluates all requests.

| Phase | Saved time (IST) | Source |
|---|---|---|
| [82 · Locked design and power](phase-82.md) | 2026-12-20 20:48:17 | milestone9 / transfer_check9 · shared run end |
| [83 · Independent evaluation](phase-83.md) | 2026-12-20 20:48:17 | milestone9 / transfer_check9 · shared run end |
| [84 · Matched editing methods](phase-84.md) | 2026-12-20 20:48:17 | milestone9 / transfer_check9 · shared run end |
| [85 · Reproducibility and transfer](phase-85.md) | 2026-12-20 20:48:17 | milestone9 / transfer_check9 · shared run end |
| [86 · Evidence and limits](phase-86.md) | 2026-12-20 20:48:17 | milestone9 / transfer_check9 · shared run end |

