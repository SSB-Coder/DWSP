# System One Decision Models for Weight-Space Programming

**Shashank S Bhat** · Research preprint · December 2026

[Paper](paper.pdf) · [Notebook](Study.ipynb) · [HTML guide](index.html) · [Phase archive](history/README.md) · [Code](research/README.md) · [Evidence](replay/README.md)

Can a small decision model guide edits to a larger language model? A controller built from d1-Omni-600M selected the layer, ranked channel groups and adjusted the strength and direction of reversible edits to Qwen3.5-2B-Base. A fixed executor used Qwen gradients to compute each update.

**All 8,000 measured interventions changed weights.** The experiment leaves open whether starting the downstream decision head from pretrained weights improved editing.

![Paired success differences by training seed and the overall 95% interval](figures/fig01.png)

## What the comparison measures

Both policies used a frozen pretrained request encoder and learned from the same evidence. F began with the pretrained decision head. G began with a randomly initialized head. In each of five training pairs, both policies edited all 800 previously studied CounterFact subjects.

| Policy | Strict successes | Requests with nearby harm |
| --- | ---: | ---: |
| F · Pretrained head | 726 / 4,000 (18.15%) | 744 / 4,000 (18.60%) |
| G · Random start | 652 / 4,000 (16.30%) | 815 / 4,000 (20.375%) |

A strict success required a positive source preference, a newly positive hidden paraphrase and no lost positive neighbor preference. The paired difference was **+1.85 percentage points** (95% interval −1.17 to +5.02). Neither superiority nor practical equivalence was established.

On a separate generation check, neither policy returned a fully matching source and paraphrase pair in 900 attempts. The unedited model had zero complete matches on 2,400 neighbor prompts, so this scorer could not establish preservation. The study concerns isolated, gradient-guided edits. It leaves autonomous weight generation and persistent improvement untested.

## Explore the study

- **For a visual walkthrough**, open [index.html](index.html) locally with the repository folders beside it. On GitHub, the HTML file opens as source. The root directory can also be served with GitHub Pages.
- **For the calculations**, open [Study.ipynb](Study.ipynb). Six short code cells use recorded outcomes. The notebook includes saved results and three original figures.
- **For the experiments**, browse [86 phases](history/README.md), [performance and thermal audits](history/audits.md) and the [research scripts](research/README.md). The [local Strategy B plan](replay/PLAN.md) covers the five new pairs after Milestone 9. [Later checks](replay/supplement/PLAN.md) are exploratory.

## Reproduce the statistics

Use Python 3.12 in a fresh environment. From the repository root, run

~~~bash
python -m pip install -r requirements.txt
python -B replay/reproduce.py
python -B replay/supplement/reproduce.py
jupyter lab Study.ipynb
~~~

The two replay scripts require only NumPy. They recompute statistics from stored outcomes on CPU. The [evidence guide](replay/README.md) explains the inputs and scope. Full training requires separate models, data and local run artifacts. This package omits private logs, model weights, raw benchmarks and generated conversations.

---

Shashank S Bhat proposed the research question and directed the experiments. OpenAI Codex helped write the code and run the experiments.
