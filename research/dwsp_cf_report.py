"""Readable figures and a single report for the benchmark experiments."""

import json
from pathlib import Path
from textwrap import shorten

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from dwsp_report import plt, save_figure

NAMES={"original":"Original Qwen","current_q8":"Current d1 Q8","current_q8_guarded":"Current Q8 + probe check",
       "native_untrained":"Untrained native","native_untrained_guarded":"Untrained native + probe check",
       "prior_varied_scorer":"Prior trained scorer","trained_raw":"New trained scorer",
       "trained_guarded":"New scorer + probe check","measured_preview_rule":"Measured-probe rule"}
MAIN=("original","current_q8","current_q8_guarded","trained_raw","trained_guarded","measured_preview_rule")
PALETTE=("#8192a2","#355e75","#59849d","#5d6fbb","#14826b","#bd754b")


def success_plot(directory,metrics):
    figure,axes=plt.subplots(1,2,figsize=(13,4.7),layout="constrained",gridspec_kw={"width_ratios":[1.2,1]})
    labels=[NAMES[key] for key in MAIN]
    scores=[metrics[key] for key in MAIN]
    measures={"rewrite":"Rewrite","blind_paraphrase":"Unseen\nparaphrase",
              "blind_neighborhood_score":"Unseen\nneighbors","counterfact_plus_score":"CounterFact+\nneighbors"}
    offsets=(-0.30,-0.18,-0.06,0.06,0.18,0.30)
    for label,row,color,d in zip(labels,scores,PALETTE,offsets,strict=True):
        axes[0].bar([x+d for x in range(len(measures))],[100*row[m] for m in measures],width=.113,color=color,label=label)
    axes[0].set_xticks(range(len(measures)),list(measures.values()))
    axes[0].set(ylabel="Preferred answer (%)",ylim=(0,104),title="CounterFact answer preference by probe")
    axes[0].grid(axis="y",alpha=.18)
    axes[0].set_axisbelow(True)
    axes[0].legend(loc="upper center",bbox_to_anchor=(0.5,-0.22),frameon=False,fontsize=8,ncol=2)
    a=[row["cohorts"]["test_a"]["strict"] for row in scores]
    b=[row["cohorts"]["test_b"]["strict"] for row in scores]
    axes[1].barh(labels,a,color="#355e75",label="Cohort A")
    axes[1].barh(labels,b,left=a,color="#44a691",label="Cohort B")
    for index,(left,right) in enumerate(zip(a,b,strict=True)):
        axes[1].text(left+right+.25,index,f"{left+right}/{scores[index]['n']}",va="center",fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set(xlim=(0,scores[0]["n"]+2),xlabel="Edits meeting all three criteria",
                title="New answer on an unseen wording, with locality")
    axes[1].legend(loc="lower right",frameon=False)
    axes[1].grid(axis="x",alpha=.18)
    axes[1].set_axisbelow(True)
    figure.suptitle("CounterFact on Qwen3.5-2B · subject-disjoint test cohorts",fontsize=14)
    save_figure(figure,directory,"counterfact_benchmark_comparison")


def edit_plot(directory,records,result):
    rows=result["models"]["trained_guarded"]["cases"]
    changed=[r for r in rows if r["action"]=="edit"]
    if not changed:
        return
    figure,(left,right)=plt.subplots(1,2,figsize=(12,max(4.7,len(changed)*.26+1.4)),layout="constrained",
                                     gridspec_kw={"width_ratios":[1.2,1]})
    indexes=list(range(len(changed)))
    labels=[f"{r['case_id']}  {shorten(r['subject'],width=32,placeholder='…')}" for r in changed]
    colors=["#15836b" if r["strict_new_fact"] else "#9f7460" for r in changed]
    for i,r in enumerate(changed):
        case=records[r["case_id"]]
        before=case["before"]["blind_paraphrases"][0]["margin"]
        after=case["candidates"][r["choice"]]["scores"]["blind_paraphrases"][0]["margin"]
        left.plot([before,after],[i,i],color=colors[i],alpha=.64,linewidth=1)
        left.scatter([before],[i],facecolors="white",edgecolors="#617787",s=25,zorder=3)
        left.scatter([after],[i],color=colors[i],s=27,zorder=4)
    left.axvline(0,color="#64748b",linestyle="--",linewidth=.9)
    left.set_yticks(indexes,labels)
    left.set_ylim(len(changed)-0.5,-0.5)
    left.set(xlabel="New answer minus old answer (log p per token)",title="Unseen wording before and after the edit")
    relative=[100*r["edit"]["weight_change"]["relative_l2"] for r in changed]
    right.barh(indexes,relative,color=colors)
    right.set_yticks(indexes,[f"Layer {r['edit']['layer']}, ×{r['edit']['strength']:g}" for r in changed])
    right.set_ylim(len(changed)-0.5,-0.5)
    right.set(xlabel="Relative L2 change of matrix (%)",title="Measured change to MLP weights")
    for axis in (left,right):
        axis.grid(axis="x",alpha=.15)
        axis.set_axisbelow(True)
    left.legend(handles=[
        Line2D([],[],marker="o",linestyle="none",markerfacecolor="white",markeredgecolor="#617787",label="Before"),
        Line2D([],[],marker="o",linestyle="none",color="#15836b",label="After, strict success"),
        Line2D([],[],marker="o",linestyle="none",color="#9f7460",label="After, criteria missed"),
    ],loc="upper center",bbox_to_anchor=(0.5,-0.055),ncol=3,frameon=False,fontsize=8)
    figure.suptitle("Actual edits chosen by the trained scorer with the probe check",fontsize=14)
    save_figure(figure,directory,"counterfact_edit_deltas")


def validation_plot(directory,result):
    train=result["training"]
    figure,axis=plt.subplots(figsize=(8.1,4),layout="constrained")
    for group in train["history"]:
        rows=group["epochs"]
        axis.plot([0]+[r["epoch"] for r in rows],
                  [train["initial"]["guarded"]["joint"]]+[r["guarded"]["joint"] for r in rows],
                  marker=".",linewidth=1.25,label=f"Learning rate {group['lr']:g}")
    chosen=train["winner"]
    axis.scatter([chosen["epoch"]],[chosen["guarded"]["joint"]],s=70,color="#14826b",marker="D",label="Saved checkpoint",zorder=3)
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.set(xlabel="Training epoch",ylabel="Joint successes on validation",
             title=f"Checkpoint selection on {chosen['examples']} validation cases")
    axis.legend(frameon=False)
    axis.grid(axis="y",alpha=.18)
    save_figure(figure,directory,"counterfact_training_validation")


def zsre_plot(directory,z):
    figure,axis=plt.subplots(figsize=(8,4),layout="constrained")
    probes={"rewrite":"Canonical","paraphrase":"Unseen rephrase","locality":"Unseen locality"}
    for stage,offset,color in (("before",-0.2,"#355e75"),("after",0.2,"#14826b")):
        bars=axis.bar([i+offset for i in range(len(probes))],
                      [100*z["metrics"][stage][k+"_token_accuracy"] for k in probes],
                      width=.36,color=color,label=stage.title())
        axis.bar_label(bars,fmt="%.1f%%",padding=3,fontsize=9)
    axis.set_xticks(range(len(probes)),list(probes.values()))
    axis.set(ylim=(0,110),ylabel="Correct target tokens (%)",title=f"zsRE transfer · frozen editor on {z['n']} cases")
    axis.grid(axis="y",alpha=.16)
    axis.set_axisbelow(True)
    axis.legend(frameon=False)
    save_figure(figure,directory,"zsre_transfer_comparison")


def report_counterfact_experiment(directory):
    directory=Path(directory)
    result=json.loads((directory/"counterfact_heldout_results.json").read_text())
    collection=json.loads((directory/"counterfact_collection.json").read_text())
    records={c["case_id"]:c for c in (json.loads(line) for line in (directory/"counterfact_candidates.jsonl").open()) if c["split"]=="test"}
    metrics=result["models"]
    success_plot(directory,metrics)
    edit_plot(directory,records,result)
    validation_plot(directory,result)
    lines=["# CounterFact weight editing on Qwen3.5-2B", "",
           f"Evaluated {metrics['original']['n']} fresh benchmark cases in two subject-disjoint cohorts. "
           f"Used {collection['counts']['train']} training subjects and {collection['counts']['validation']} validation subjects.",
           "", "Each candidate is a real rank-one weight edit. The fit and decision used the canonical wording, the first published "
           "paraphrase, and two published neighbors. Scoring reserved the second paraphrase, the other eight neighbors, "
           "and their CounterFact+ prompts. The test uses the published answer-preference metrics on this probe split.",
           "", "| Selector | Canonical | Unseen paraphrase | Neighbor score | CounterFact+ score | Mean CounterFact+ KL | Strict successes |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for key in NAMES:
        if key in metrics:
            m=metrics[key]
            lines.append(f"| {NAMES[key]} | {m['rewrite']:.1%} | {m['blind_paraphrase']:.1%} | {m['blind_neighborhood_score']:.1%} | "
                         f"{m['counterfact_plus_score']:.1%} | {m['mean_counterfact_plus_kl']:.4f} | {m['strict_new_fact']}/{m['n']} |")
    lines.extend(["", "A strict success makes the requested answer win on the canonical prompt, flips the unseen paraphrase, "
                  "and preserves every previously correct unseen neighbor. The probe check admits candidates whose requested "
                  "answer wins in both visible wordings and whose visible neighbors are preserved.",
                  "", f"A strict success existed among the candidate edits for {result['test_candidate_availability']['strict']} test cases."])
    lines.extend(["","| Matched comparison | Strict-success difference | Paired bootstrap 95% interval |",
                  "|---|---:|---:|"])
    pairs=(("trained_raw","current_q8"),("trained_guarded","current_q8_guarded"),("trained_guarded","measured_preview_rule"))
    for a,b in pairs:
        paired=result["paired_strict_comparisons"][f"{a}_vs_{b}"]
        lo,hi=paired["percentile_interval_95"]
        lines.append(f"| {NAMES[a]} vs {NAMES[b]} | {paired['paired_percentage_point_difference']:+.1f} pp | {lo:+.1f} to {hi:+.1f} pp |")
    successes=[r for r in metrics["trained_guarded"]["cases"] if r["strict_new_fact"]]
    if successes:
        lines.extend(["", "## Successful trained-scorer edits", "",
                      "The requested answer changes below are counterfactual benchmark targets.", "",
                      "| Case | Subject | Requested change | Layer | Weight entries changed | Unseen margin before → after |",
                      "|---:|---|---|---:|---:|---:|"])
        for row in successes:
            record=records[row["case_id"]]
            before=record["before"]["blind_paraphrases"][0]["margin"]
            after=record["candidates"][row["choice"]]["scores"]["blind_paraphrases"][0]["margin"]
            edit=row["edit"]
            subject=row["subject"].replace("|","/")
            old,new=(row[field].replace("|","/") for field in ("old","new"))
            lines.append(f"| {row['case_id']} | {subject} | {old} → {new} | {edit['layer']} | "
                         f"{edit['weight_change']['entries_changed']:,} | {before:+.2f} → {after:+.2f} |")
    retest=directory/"counterfact_retest.json"
    if retest.exists():
        r=json.loads(retest.read_text())
        lines.extend(["",f"Reapplied {r['unique_case_edits_reapplied']} unique selected edits from saved factors on a fresh Qwen load. "
                      f"Maximum answer-margin difference from the first measurement was {r['max_margin_difference']:.2g}."])
    zsre=directory/"zsre_transfer_results.json"
    if zsre.exists():
        z=json.loads(zsre.read_text())
        zsre_plot(directory,z)
        lines.extend(["", "## zsRE transfer", "",
                      f"Applied one editor configuration selected on CounterFact validation to {z['n']} fresh zsRE cases. "
                      "Fit used the official source question only. The published rephrase and locality items were reserved for scoring. "
                      "This section tests the fixed editor configuration.",
                      "", "| Target-token accuracy | Before | After |", "|---|---:|---:|"])
        for name in ("rewrite","paraphrase","locality"):
            lines.append(f"| {name.title()} | {z['metrics']['before'][name+'_token_accuracy']:.1%} | {z['metrics']['after'][name+'_token_accuracy']:.1%} |")
        lines.append(f"\nFull-answer correction with a new unseen rephrase win and preserved locality: {z['metrics']['strict_heldout_flip']}/{z['n']}.")
    (directory/"counterfact_research_report.md").write_text("\n".join(lines)+"\n")
