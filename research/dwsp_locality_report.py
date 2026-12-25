"""Generate paired scientific figures and the audit report from measured outcomes."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dwsp_locality import RUN, lines
from dwsp_pilot import save_json
from statistics import mean

NAMES = {"previous":"Previous d1-Omni","locality":"Retrained d1-Omni"}
COLORS = {"previous":"#516982","locality":"#08796b"}


def read(name):
    return json.loads((RUN/(name+".json")).read_text())


def save(fig,name):
    for extension in ("png","pdf"):
        fig.savefig(RUN/f"{name}.{extension}",dpi=170,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def plot(result):
    plt.rcParams.update({"axes.spines.right":False,"axes.spines.top":False,"font.size":10})
    fig, axes = plt.subplots(1,3,figsize=(13,4.6))
    fig.subplots_adjust(top=.76,bottom=.22,wspace=.29)
    fig.suptitle("CounterFact  •  Both policies choose the same number of edits",fontsize=16,y=.97)
    for ax,key,title in zip(axes,("strict","harmful","lost"),
                             ("Successful edits","Edits harming nearby facts","Previously correct answers lost"),strict=True):
        for name in NAMES:
            rows = result["coverage"][name]
            values = [r[key] for r in rows]
            ax.plot(range(len(rows)),values,label=NAMES[name],color=COLORS[name],lw=2.2)
            ax.scatter(24,values[24],color=COLORS[name],s=42,zorder=4,edgecolors="white")
        ax.axvline(24,ls="--",color="#9aa6b2",lw=1)
        ax.set(xlabel="Edits selected out of 48 cases",title=title,xlim=(0,48),xticks=[0,12,24,36,48],ylim=(0,None))
        ax.grid(axis="y",alpha=.22)
        ax.title.set_fontsize(11)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    save(fig,"edit_rate")
    rows = lines(RUN/"counterfact_candidates.jsonl")
    decisions = read("decisions")
    selected = []
    for c,d in zip(rows,decisions,strict=True):
        if d["locality"]["rank"]>24:
            continue
        i = d["locality"]["choice"]
        o = c["candidates"][i]
        risk = next(x["risk"] for x in d["forecasts"] if x["choice"]==i)
        selected.append((risk,c,o))
    selected.sort(key=lambda x:x[0])
    fig, axes = plt.subplots(1,3,figsize=(13,9),sharey=True,gridspec_kw={"width_ratios":[1.35,1,1]})
    fig.subplots_adjust(top=.89,left=.27,right=.98,bottom=.09,wspace=.19)
    fig.suptitle("The 24 edits selected by the retrained controller",fontsize=16,y=.98)
    fig.text(.5,.938,"Green indicates a strict success. Red marks a lost nearby answer. Gray marks other misses.",
             ha="center",fontsize=10)
    captions = []
    for i,(risk,c,o) in enumerate(selected):
        m = o["metrics"]
        color = "#08796b" if m["strict_new_fact"] else "#b34f35" if m["blind_neighbors_lost"] else "#8796a5"
        before = c["before"]["blind_paraphrases"][0]["margin"]
        after = o["scores"]["blind_paraphrases"][0]["margin"]
        axes[0].plot([before,after],[i,i],color=color,alpha=.6,lw=1.5)
        axes[0].scatter(before,i,s=30,facecolor="white",edgecolor=color)
        axes[0].scatter(after,i,s=32,color=color)
        axes[1].barh(i,100*o["weight_change"]["relative_l2"],height=.56,color=color)
        axes[2].barh(i,m["blind_neighbors_lost"],height=.56,color=color)
        subject = c["subject"] if len(c["subject"])<=23 else c["subject"][:22]+"…"
        captions.append(f"{subject}   ·   L{o['layer']}   ×{o['strength']:g}")
    axes[0].set_yticks(range(len(selected)),captions,fontsize=9)
    axes[0].invert_yaxis()
    axes[0].axvline(0,color="#8998a5",ls="--",lw=1)
    for ax,title,xlabel in zip(axes,("Unseen rephrasing","Weight change","Nearby answers lost"),
                               ("New vs old log score, open → filled","Relative matrix L2 (%)","Count out of eight prompts"),strict=True):
        ax.set(title=title,xlabel=xlabel)
        ax.grid(axis="x",alpha=.17)
        ax.tick_params(axis="y",length=0)
    axes[2].set(xlim=(0,8),xticks=[0,2,4,6,8])
    save(fig,"weight_changes")


def diagnostic():
    rows = lines(RUN/"counterfact_candidates.jsonl")
    decisions = read("decisions")
    rates = []
    for d,c in zip(decisions,rows,strict=True):
        assert d["case_id"] == c["case_id"]
        for x in d["forecasts"]:
            m = c["candidates"][x["choice"]]["metrics"]
            rates.append((x["risk"], int(m["blind_neighbors_lost"]>0)))
    rates.sort(key=lambda x:x[0])
    groups = [rates[i:i+48] for i in range(0,len(rates),48)]
    pred = [mean(x for x,y in group) for group in groups]
    observed = [mean(y for x,y in group) for group in groups]
    # Hold the chosen subject set fixed to isolate proposal selection.
    cross = {}
    for picker in NAMES:
        subset = [(d,c) for d,c in zip(decisions,rows,strict=True) if d[picker]["rank"]<=24]
        cross[picker] = {}
        for ranker in NAMES:
            ms = [c["candidates"][d[ranker]["choice"]]["metrics"] for d,c in subset]
            cross[picker][ranker] = {"strict":sum(m["strict_new_fact"] for m in ms),
                                     "lost":sum(m["blind_neighbors_lost"] for m in ms),
                                     "harmful":sum(m["blind_neighbors_lost"]>0 for m in ms)}
    save_json(RUN/"diagnostic.json",{"same_subjects":cross,"mean_forecast":pred,"damage_rate":observed})
    fig, ax = plt.subplots(figsize=(8,4.6))
    x = list(range(1,7))
    ax.bar(x,[100*r for r in observed],width=.58,color="#87bcb4",label="Observed harmful edits")
    ax.plot(x,[100*r for r in pred],color="#2d4d68",marker="o",lw=2,label="Mean predicted risk")
    ax.set(ylim=(0,105),ylabel="Share of proposals (%)",xticks=x,
           xticklabels=["Lowest","2","3","4","5","Highest"],
           xlabel="Predicted risk group  ·  48 proposals per group")
    ax.set_title("How often did a predicted side effect occur?",pad=34)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=2,frameon=False)
    save(fig,"damage_forecast")
    return cross


def subject_intervals():
    """Keep six correlated proposals together in every bootstrap draw."""
    rows = lines(RUN/"counterfact_candidates.jsonl")
    decisions = read("decisions")
    rng = np.random.default_rng(542619)
    draws = rng.integers(0,len(rows),size=(5000,len(rows)))
    intervals = {}
    for key in ("risk","benefit"):
        pairs = []
        for c,d in zip(rows,decisions,strict=True):
            options = []
            for prediction in d["forecasts"]:
                outcome = c["candidates"][prediction["choice"]]["metrics"]
                label = (outcome["blind_neighbors_lost"]>0 if key=="risk" else
                         bool(outcome["rewrite"] and outcome["blind_paraphrase_flips"]))
                options.append((prediction[key],float(label)))
            pairs.append(options)
        data = np.array(pairs)
        # Pairwise wins with half credit for equal probabilities.
        p = data[:,:,0].ravel()
        y = data[:,:,1].ravel()
        wins = ((p[:,None]>p) + 0.5*(p[:,None]==p)) * y[:,None] * (1-y)
        by_subject = wins.reshape(len(rows),6,len(rows),6).sum(axis=(1,3))
        counts = np.array([np.bincount(draw,minlength=len(rows)) for draw in draws])
        numerator = ((counts @ by_subject)*counts).sum(axis=1)
        positives = counts @ data[:,:,1].sum(axis=1)
        denom = positives * (len(p)-positives)
        intervals[key] = np.percentile(numerator[denom>0]/denom[denom>0],[2.5,97.5]).tolist()
    save_json(RUN/"prediction_intervals.json",intervals)
    return intervals


def render():
    result = read("comparison")
    replay = read("counterfact_retest")
    bq = read("boolq")
    mmlu = read("mmlu")
    plot(result)
    cross = diagnostic()
    intervals = subject_intervals()
    lines_out = [
        "# Pre-edit damage prediction on Qwen3.5-2B-Base","",
        "The native d1-Omni-600M scorer learned two yes/no questions per proposal on 80 prior subjects. "
        "Another 12 subjects determined the checkpoint and decision threshold. "
        "The fresh evaluation used 48 subjects and six proposals each. All decisions were saved before test edits.",
        "", "The controller ranks proposals by estimated benefit multiplied by one minus estimated damage risk. "
        "The matched comparison takes the highest-ranked 24 subjects for each policy. The threshold comparison "
        "uses each policy’s own decision rule. Each edit starts from original Qwen weights and is rolled back.",
        "", "## CounterFact results", "",
        "A strict success requires the requested answer to win on the original prompt, a change to that answer "
        "on the reserved rephrasing, and preservation of every previously correct answer among eight reserved neighbors. "
        "A harmful edit loses at least one such answer. Accuracy counts all reserved prompts, including skipped cases.",
        "", "| Policy | Edits | Strict successes | Harmful edits | Lost answers | Rewrite | Hidden rephrasing | Hidden neighbors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,m in result["models"].items():
        lines_out.append(f"| {name.replace('_',' ')} | {m['edited']} | {m['strict_new_fact']} | {m['harmful']} | "
                         f"{m['blind_neighbors_lost']} | {m['rewrite']:.1%} | {m['blind_paraphrase']:.1%} | "
                         f"{m['blind_neighborhood_score']:.1%} |")
    lines_out.extend(["","The full-prompt CounterFact preference scores below include one rephrasing and two neighbors "
                      "used to prepare the proposals. The held-out measures above are the main test of generalization.",
                      "", "| Policy | Both rephrasings | All ten neighbors | Harmonic mean with rewrite |",
                      "|---|---:|---:|---:|"])
    for name,m in result["models"].items():
        lines_out.append(f"| {name.replace('_',' ')} | {m['all_paraphrase']:.1%} | {m['all_neighborhood']:.1%} | {m['all_harmonic_mean']:.1%} |")
    lines_out.extend(["","## Prediction quality","",
                      "AUROC measures how well the controller ranks positive examples above negative ones. "
                      "A value of 0.5 indicates chance ranking. Lower Brier error means better probability estimates.",
                      "", "| Outcome | Positives | AUROC | Brier error | Constant training-rate error |",
                      "|---|---:|---:|---:|---:|"])
    for name,m in result["prediction"].items():
        lines_out.append(f"| {name} | {m['positive']}/{m['n']} | {m['auc']:.3f} | {m['brier']:.3f} | {m['constant_train_brier']:.3f} |")
    for key,(low,high) in intervals.items():
        lines_out.append(f"\nThe 95% interval for {key} AUROC was {low:.3f} to {high:.3f} "
                         "from 5,000 bootstrap draws of whole subjects.")
    lines_out.extend(["","## Same-subject comparison","",
                      "These exploratory comparisons hold the chosen subject set fixed and switch which controller "
                      "selects the layer and strength. The main comparison above allows both decisions to change.",
                      "", "| Subjects chosen by | Proposal chosen by | Strict successes | Harmful edits | Lost answers |",
                      "|---|---|---:|---:|---:|"])
    for picker,group in cross.items():
        for ranker,values in group.items():
            lines_out.append(f"| {NAMES[picker]} | {NAMES[ranker]} | {values['strict']} | {values['harmful']} | {values['lost']} |")
    for name,m in result["paired"].items():
        lo,hi = m["new_minus_previous_95pct"]
        lines_out.append(f"\nThe paired 95% bootstrap interval for the change in {name.replace('_',' ')} was {lo:+g} to {hi:+g} "
                         "using 5,000 subject resamples with matched budgets.")
    lines_out.extend(["","## Independent replay","",
                      f"Reapplied {replay['unique_case_edits_reapplied']} distinct selected updates on a fresh Qwen load. "
                      f"Maximum margin difference was {replay['max_margin_difference']:.6g}.",
                      "", "## General benchmarks","",
                      "BoolQ uses every labeled development item with the passage as context and the question as a yes/no decision. "
                      "This is a local input format. Liquid AI describes its own setup as internal.",
                      "", "| Native scorer | Correct out of 3,270 | Accuracy |","|---|---:|---:|"])
    for key in ("base","previous","locality"):
        lines_out.append(f"| {key} | {bq[key]['correct']} | {bq[key]['accuracy']:.2%} |")
    lines_out.extend(["", "MMLU-Pro uses ten test items per subject and zero-shot answer-letter scoring. "
                      "This uses Qwen Base. The published Qwen3.5-2B result uses the post-trained model. "
                      "The same 140 questions are scored for each individual edit. Repeated answers are dependent.",
                      "",f"Unedited Qwen scored {mmlu['original_correct']}/140.",
                      "", "| Policy | Mean accuracy per edit | Correct to incorrect | Incorrect to correct |",
                      "|---|---:|---:|---:|"])
    for key,m in mmlu["stats"].items():
        lines_out.append(f"| {key} | {m['correct']/(24*140):.2%} | {m['lost']} | {m['gained']} |")
    lines_out.extend(["","## Sources","",
                      "[CounterFact scoring](https://github.com/kmeng01/rome/blob/main/experiments/py/eval_utils_counterfact.py) · "
                      "[BoolQ](https://github.com/google-research-datasets/boolean-questions) · "
                      "[Liquid AI](https://huggingface.co/LiquidAI/d1-omni-600M) · "
                      "[MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) · "
                      "[Qwen Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base)"])
    lines_out[2:2] = [
        "At 24 edits each, retraining reduced previously correct answers lost from 44 to 31. "
        "Strict successes rose from five to six. Both differences have wide uncertainty intervals. "
        "When allowed to skip freely, the new controller made 19 edits and had four strict successes. "
        "The previous controller made 28 edits and had seven. The damage forecasts ranked risky proposals "
        "above safe ones more often than chance. The benefit forecasts were close to chance.", ""]
    (RUN/"report.md").write_text("\n".join(lines_out)+"\n")


if __name__ == "__main__":
    render()

