"""Phase 15 research notebook, static figures and full decision tables."""
from html import escape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase15_data import ROOT, SEEDS, read
from phase15_metrics import measure, transfer_results, general
from phase15_train import VERSIONS
from dwsp_pilot import save_json

NAMES={"A":"A · frozen","A_refit":"A · refit","B":"B · evidence","C":"C · joint","D":"D · pairwise"}
COLORS=["#4e6276","#949eac","#ae632d","#167963","#654a97"]
CHARTS=("matched","prediction","coverage","development","benchmarks","weight_effects")


def export(fig,name):
    fig.savefig(ROOT/f"{name}.png",dpi=135,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def figures(result):
    plt.rcParams.update({"axes.spines.right":False,"axes.spines.top":False,"font.size":10,
                         "axes.titleweight":"normal","axes.titlepad":12,"axes.axisbelow":True})
    stats=result["policies"]
    y=np.arange(len(VERSIONS))
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True,layout="constrained")
    fig.suptitle("CounterFact   /   100 edits per policy on 200 fresh subjects",fontsize=15)
    for ax,key,title in zip(axes,("strict","harmful","lost"),("Strict successes ↑","Harmful edits ↓","Nearby answers lost ↓")):
        vals=[stats[name]["matched"][key] for name in VERSIONS]
        bars=ax.barh(y,vals,height=.56,color=COLORS)
        ax.bar_label(bars,padding=4)
        ax.set(yticks=y,yticklabels=NAMES.values(),xlim=(0,max(vals+[1])*1.19),title=title)
        ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis()
    export(fig,"matched")
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True,layout="constrained")
    fig.suptitle("Forecast accuracy   /   95% intervals resampling whole subjects",fontsize=15)
    for ax,key,title,goal in zip(axes,("benefit","risk"),("Both wordings will work","A nearby answer will break"),(.70,.75)):
        ax.axvline(.5,color="#8796a5",ls="--")
        ax.axvline(goal,color="#08796b",ls=":")
        for i,name in enumerate(VERSIONS):
            summary=stats[name][key]
            left,right=summary["ci"]
            ax.plot([left,right],[i,i],color=COLORS[i],lw=2)
            ax.scatter(summary["auc"],i,color=COLORS[i],s=50,zorder=4)
            ax.text(.97,i,f"{summary['auc']:.3f}",va="center",ha="left")
        ax.set(yticks=y,yticklabels=NAMES.values(),title=title,xlim=(.20,1.13),xticks=[.3,.4,.5,.6,.7,.8,.9,1.],
               xlabel="AUROC · dashed = chance · dotted = target")
        ax.set_ylim(4.6,-.6)
    export(fig,"prediction")
    fig,axes=plt.subplots(1,3,figsize=(13,4.3))
    fig.subplots_adjust(top=.78,bottom=.24,wspace=.26)
    fig.suptitle("How outcomes change when the controller edits more often",fontsize=15)
    for j,(ax,title) in enumerate(zip(axes,("Strict successes","Harmful edits","Nearby answers lost"))):
        for i,name in enumerate(VERSIONS):
            ax.plot([0]+[row[j] for row in stats[name]["curve"]],label=NAMES[name],color=COLORS[i],lw=1.8)
        ax.axvline(100,ls="--",color="#aab5bd")
        ax.set(xlim=(0,200),ylim=(0,None),title=title,xlabel="Edits selected")
        ax.grid(axis="y",alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=5,frameon=False)
    export(fig,"coverage")
    fig,axes=plt.subplots(2,2,figsize=(11,6.5),sharex=True,layout="constrained")
    fig.suptitle("Validation   /   Strict successes minus harmful edits at 40 edits",fontsize=14)
    for ax,name in zip(axes.flat,VERSIONS[1:]):
        for seed,color in zip(SEEDS,("#446a92","#08796b","#a35b30")):
            trial=read(ROOT/f"fit_{name}_{seed}.json")
            ax.plot([r["epoch"] for r in trial["history"]],[r["strict"]-r["harm"] for r in trial["history"]],
                    label=str(seed),color=color)
        win=read(ROOT/"checkpoints.json")[name]["best"]
        ax.scatter(win["epoch"],win["strict"]-win["harm"],marker="*",s=130,color="#252c39",zorder=4)
        ax.set(title=NAMES[name],xlabel="Epoch",xticks=[1,5,10,15,20])
        ax.grid(alpha=.2)
    axes[0,0].legend(ncol=3,fontsize=8,frameon=False,title="Seeds · star = selected checkpoint")
    export(fig,"development")
    fig,axes=plt.subplots(1,3,figsize=(12,4.5),sharey=True,layout="constrained")
    fig.suptitle("Generalization checks   /   dashed line shows the unmodified model",fontsize=14)
    g=result["general"]
    z=result["zsre"]
    for ax,key,title,base in zip(axes,("boolq","mmlu","rephrase"),("BoolQ · 3,270 items","MMLU-Pro · 140 items","zsRE · hidden rephrasing"),
                                 (g["base_d1"],g["qwen"],z["original"]["matched"]["rephrase"])):
        vals=[100*(z[v]["matched"][key] if key=="rephrase" else g[v][key]) for v in VERSIONS]
        bars=ax.barh(y,vals,color=COLORS,height=.55)
        ax.axvline(100*base,color="#283944",ls="--",lw=1.2)
        for bar,val in zip(bars,vals):
            ax.text(max(100*base,val)+2,bar.get_y()+bar.get_height()/2,f"{val:.1f}",va="center")
        ax.set(xlim=(0,110),title=title,yticks=y,yticklabels=NAMES.values(),
               xlabel="Token accuracy (%)" if key=="rephrase" else "Accuracy (%)")
    axes[0].invert_yaxis()
    export(fig,"benchmarks")
    fig,axes=plt.subplots(1,4,figsize=(14,4.5),sharex=True,sharey=True)
    fig.subplots_adjust(top=.79,bottom=.25,wspace=.14)
    fig.suptitle("Each selected edit   /   weight change and gain on the hidden wording",fontsize=14)
    decisions=read(ROOT/"test_decisions.json")
    outcomes=[read(ROOT/"outcomes"/f"{i:04}.json") for i in range(200)]
    for ax,name in zip(axes,("A","B","C","D")):
        buckets={"Strict success":[],"Lost nearby answers":[],"Other miss":[]}
        for c,d in zip(outcomes,decisions,strict=True):
            o=c["candidates"][d[name]["matched"]]
            if o["action"]=="none":
                continue
            m=o["metrics"]
            gain=o["scores"]["blind_paraphrases"][0]["margin"]-c["before"]["blind_paraphrases"][0]["margin"]
            category="Strict success" if m["strict_new_fact"] else "Lost nearby answers" if m["blind_neighbors_lost"] else "Other miss"
            buckets[category].append((100*o["weight_change"]["relative_l2"],gain))
        for (label,group),color in zip(buckets.items(),("#08796b","#b8533b","#8999aa")):
            ax.scatter([x for x,_ in group],[v for _,v in group],label=label,color=color,alpha=.72,s=22)
        ax.axhline(0,color="#8999aa",lw=.9,ls="--")
        ax.set(title=NAMES[name],xlabel="Matrix change (%)")
    axes[0].set_ylabel("Change in answer margin (log p/token)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    export(fig,"weight_effects")


def report(result):
    s=result["policies"]
    doc=["# Phase 15 · Predicting weight-edit effects before applying them","",
         "Qwen3.5-2B-Base and d1-Omni-600M on the RTX 3050. Each candidate is a temporary rank-one update. "
         "The controller uses summaries of unmodified activations, gradients and proposed changes. "
         "No measured test edit outcomes enter its decisions. Each edit starts from restored Qwen weights.",
         "", "The study used 400 training subjects including 140 prior subjects, 80 validation subjects and 200 new CounterFact subjects. "
         "Six proposals per subject yield 4,080 labeled candidates. The second paraphrase and eight neighboring prompts were reserved for scoring. "
         "Both the matched and freely chosen decisions were locked before evaluating test edits.",
         "", "A uses the frozen Phase 14 scorer. A refit repeats its two-question approach on the expanded training set. "
         "B adds estimated target gains and treats an already-correct paraphrase as a win when it stays correct. "
         "C adds separate original, paraphrase and severity targets. D adds within-subject pairwise ranking. "
         "All fitted variants train the existing scoring head on three seeds. A validation score selects the checkpoint.",
         "", "A strict success favors the requested answer over the old one on the original and flips the hidden wording without losing a previously correct nearby answer. "
         "A joint success also allows an already-correct hidden wording. Harm means at least one nearby answer was lost. "
         "Each nearby accuracy includes all 1,600 hidden prompts, including skipped subjects."]
    a,d=s["A"]["matched"],s["D"]["matched"]
    low,high=s["D"]["diff_vs_A_95"][0]
    doc.extend(["","## Main findings","",
        f"**D lost fewer nearby answers.** It lost {d['lost']} compared with {a['lost']} for A at the same 100-edit budget. "
        f"Strict successes rose from {a['strict']} to {d['strict']}. The paired 95% interval for that difference runs from {low:+.0f} to {high:+.0f}, "
        "so the evidence for more successes is inconclusive. Intervals are per comparison, without a multiple-comparison correction.",
        "",f"**B predicted effectiveness best** (AUROC {s['B']['benefit']['auc']:.3f}). It had {result['zsre']['B']['matched']['strict']} strict successes in 20 zsRE edits. "
        "D had none and skipped all 40 at its own cutoff. Specialized scoring heads lost accuracy on BoolQ, and no version met every study target. "
        "The original checkpoints remain unchanged."])
    doc.extend(["","## How to read the results","",
        "CounterFact compares the requested answer with the old answer using mean log probability per token. "
        "A win does not guarantee the model would generate the requested text freely. "
        "In the fixed-budget comparison, each controller chooses its own 100 subjects. The same-subject comparison isolates which proposal it chose.",
        "", "One subject (4193) tied at screening and slightly favored the requested answer (+0.0625) when evaluated in a batch. "
        "All policies skipped this case under both selection rules. Before and after measurements use the same evaluation batches. "
        "Replay checks repeatability on the same subjects. They do not increase the test sample size."])
    for mode,title in (("matched","100 edits each"),("natural","Validation thresholds"),("same_A_subjects","Same 100 subjects selected by A")):
        doc.extend(["","## "+title,"","| Model | Edits | Strict | Joint | Harmful | Answers lost | Nearby accuracy | CounterFact+ |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for v in VERSIONS:
            r=s[v][mode]
            doc.append(f"| {NAMES[v]} | {r['edits']} | {r['strict']} | {r['joint']} | {r['harmful']} | {r['lost']} | {r['locality']:.1%} | {r['cfplus']:.1%} |")
    doc.extend(["","## Forecasts before editing","",
                "AUROC measures ranking across all 1,200 proposals. Chance is 0.50. The 95% intervals use 5,000 subject-level draws. "
                "All policies are scored against the same post-edit target on both wordings. A learned a stricter flip target. "
                "The safety and effectiveness goals were set before training.","",
                "| Model | Benefit AUROC | Damage AUROC | Change in strict successes vs A, 95% interval | Change in answers lost vs A, 95% interval |",
                "|---|---:|---:|---:|---:|"])
    for v in VERSIONS:
        r=s[v]
        pair=r["diff_vs_A_95"]
        doc.append(f"| {NAMES[v]} | {r['benefit']['auc']:.3f} | {r['risk']['auc']:.3f} | {pair[0][0]:+.0f} to {pair[0][1]:+.0f} | {pair[2][0]:+.0f} to {pair[2][1]:+.0f} |")
    doc.extend(["","## Benchmark checks","",
        f"Unmodified Qwen scored {result['unedited']['locality']:.1%} on hidden neighbors and {result['unedited']['cfplus']:.1%} on CounterFact+. "
        f"At least one strict candidate existed for {result['strict_possible']}/200 subjects. "
        f"Independent replay checked {result['distinct_replayed']} distinct selected case and edit combinations. "
        f"Maximum answer-margin difference was {result['max_drift']:.6g}.",
        "", "BoolQ uses the complete labeled development split with the passage as context and the question as a native yes/no decision. "
        "MMLU-Pro uses a fixed 140-question zero-shot letter-scoring sample across 14 categories for ten seeded individual edits per controller. "
        "These local formats differ from vendor evaluations. The installed Qwen checkpoint is Base. "
        "zsRE uses 40 independent subjects and a 20-edit budget. It fits only the published source question, uses its supplied prediction or alternative as foil, "
        "repeats the source margin in the second input slot and reserves the rephrase and locality answer for token scoring.",
        "", "| Scorer | BoolQ | MMLU-Pro | zsRE rewrite | zsRE rephrase | zsRE locality | zsRE strict |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for v in ("original",*VERSIONS):
        z=result["zsre"][v]["matched"]
        g=result["general"]
        b,m=(g["base_d1"],g["qwen"]) if v=="original" else (g[v]["boolq"],g[v]["mmlu"])
        doc.append(f"| {NAMES.get(v,'Unmodified')} | {b:.2%} | {m:.2%} | {z['rewrite']:.1%} | {z['rephrase']:.1%} | {z['locality']:.1%} | {z['strict']} |")
    transfer=read(ROOT/"zs_decisions.json")
    doc.extend(["","## zsRE with each controller’s own cutoff","",
                "The table above compares 20 selected edits each. These results allow each controller to skip freely.",
                "", "| Scorer | Edits out of 40 | Strict successes | Rephrase | Locality |",
                "|---|---:|---:|---:|---:|"])
    for v in VERSIONS:
        n=sum(d[v]["natural"]!=d["skip"] for d in transfer)
        row=result["zsre"][v]["natural"]
        doc.append(f"| {NAMES[v]} | {n} | {row['strict']} | {row['rephrase']:.1%} | {row['locality']:.1%} |")
    doc.extend(["","## CounterFact prompt-level scores","",
                "Both rephrasings and all ten neighbors include the visible examples used to fit each candidate. "
                "The first tables use only hidden neighbors. The harmonic mean combines rewrite, both rephrasings, "
                "and all neighbors. CounterFact+ KL is the mean next-token divergence in nats on reserved prefixed prompts.",
                "", "| Model | Rewrite | Hidden rephrasing | Both rephrasings | All neighbors | Harmonic mean | CounterFact+ KL |",
                "|---|---:|---:|---:|---:|---:|---:|"])
    for v in ("original",*VERSIONS):
        r=result["unedited"] if v=="original" else s[v]["matched"]
        doc.append(f"| {NAMES.get(v,'Unmodified')} | {r['rewrite']:.1%} | {r['hidden_rephrase']:.1%} | {r['all_paraphrase']:.1%} | {r['all_neighbors']:.1%} | {r['harmonic']:.1%} | {r['kl']:.3f} |")
    doc.extend(["","## Prespecified goals at 100 edits","",
                "Thresholds are descriptive study targets. The two forecasts are assessed on 1,200 proposals. "
                "Repeated proposals from one subject stay together in confidence intervals.",
                "","| Model | Benefit ≥ 0.70 | Risk ≥ 0.75 | Strict ≥ 40% | Harm ≤ 35% | Neighbors ≥ 85% |",
                "|---|---:|---:|---:|---:|---:|"])
    for v in VERSIONS:
        r=s[v]
        a=r["matched"]
        goals=[r["benefit"]["auc"]>=.70,r["risk"]["auc"]>=.75,a["strict_rate"]>=.40,a["harm_rate"]<=.35,a["locality"]>=.85]
        doc.append("| "+NAMES[v]+" | "+" | ".join("Met" if flag else "Missed" for flag in goals)+" |")
    doc.extend(["","[CounterFact and zsRE data](https://rome.baulab.info/data/dsets/) · "
               "[CounterFact scoring](https://github.com/kmeng01/rome/blob/main/experiments/py/eval_utils_counterfact.py) · "
               "[CounterFact+](https://aclanthology.org/2023.findings-acl.733/) · "
               "[BoolQ](https://github.com/google-research-datasets/boolean-questions) · "
               "[MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)"])
    return "\n".join(doc)+"\n"


def trace_table(kind):
    body=[]
    for i,d in enumerate(read(ROOT/f"{kind}_decisions.json")):
        c=read(ROOT/"outcomes"/f"{i:04}.json") if kind=="test" else None
        body.append(f"<details><summary>{d['id']} · {escape(d['subject'])}</summary>")
        if c:
            body.append("<p>Relative matrix change and number of entries changed by option</p><ul>")
            for a in d["inputs"]:
                j=a["index"]
                w=c["candidates"][j]["weight_change"]
                body.append(f"<li>{j} · layer {a['layer']} × {a['strength']} · {w['relative_l2']:.3%} · {w['entries_changed']:,} entries</li>")
            body.append("</ul>")
        for v in VERSIONS:
            x=d[v]
            body.append(f"<p><b>{NAMES[v]}</b> · preferred option {x['choice']} · matched {x['matched']} · threshold {x['natural']} · skip option {d['skip']}</p>")
            body.append("<table><tr><th>Option</th><th>Layer</th><th>Scale</th><th>Benefit</th><th>Risk</th><th>Score</th><th>Hidden change</th><th>Nearby lost</th></tr>")
            for a,p,score in zip(d["inputs"],x["probabilities"],x["scores"],strict=True):
                idx=a["index"]
                if c:
                    o=c["candidates"][idx]
                    change=f"{c['before']['blind_paraphrases'][0]['margin']:+.2f} → {o['scores']['blind_paraphrases'][0]['margin']:+.2f}"
                    damage=o["metrics"]["blind_neighbors_lost"]
                else:
                    change=damage="see transfer log"
                body.append(f"<tr><td>{idx}</td><td>{a['layer']}</td><td>{a['strength']}</td><td>{p[0]:.3f}</td><td>{p[1]:.3f}</td><td>{score:.3f}</td><td>{change}</td><td>{damage}</td></tr>")
            body.append("</table>")
        body.append("</details>")
    return "".join(body)


def main():
    result=measure()
    result["zsre"]=transfer_results()
    result["general"]=general()
    save_json(ROOT/"metrics.json",result)
    figures(result)
    print("Finished benchmark and figure checks")


if __name__=="__main__":
    main()

