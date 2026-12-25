# Experimental source archive

The scripts here document the local GPU study. For a runnable, model-free check, start in [replay](../replay/README.md). This source snapshot alone cannot train the controllers or regenerate the original answers. The local working directory also had benchmark data, weights, derived caches, private run records, a paper-building toolchain and a Linux user scope. None of these is bundled.

| Question | Starting points |
|---|---|
| How did the repair pilots work? | [Pilot](dwsp_pilot.py), [counterfactual trials](dwsp_cf_experiment.py), [training](dwsp_cf_train.py) |
| What was supplied to d1? | [Traces](milestone4_trace.py), [graph](milestone5_graph.py), [features](milestone9.py) |
| How did a score become a weight change? | [Policy](milestone9_train.py), [executor](milestone6_collect.py), [evaluation](milestone9_eval.py) |
| What did Strategy B add? | [Fitting](revision_b_fit.py), [controls](revision_b_numeric.py), [trials](revision_b_trials.py), [generation](revision_b_language.py) |
| How were outcomes checked? | [Verifier](revision_b_verify.py), [statistical analysis](output/revision_b/analysis.py), [later checks](output/revision_cpu/validate.py) |

The numbered milestone scripts contain the study logic, guard, evaluation and reporting stages. The public copies preserve the source, with local home paths made portable in `build_research_report.py`, `dwsp_models.py`, `milestone2_results.py`, `milestone3_results.py`, `milestone4_results.py`, `milestone5_results.py`. Historical scripts refer to the original working layout. Some launch GPU jobs, download data, write files or build local reports. Inspect them before use. The archived dependency file is partial and specific to that setup. The root requirements cover the public notebook and replay.

No pretrained weights, model implementations from third parties, benchmark corpora or raw continuation logs are redistributed here.
