"""Render paper-style static figures from saved experiment results."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_figure(figure, directory, name):
    figure.savefig(directory / f"{name}.png", dpi=180, facecolor="white", bbox_inches="tight")
    figure.savefig(directory / f"{name}.pdf", facecolor="white", bbox_inches="tight")
    plt.close(figure)


def report_pilot(directory):
    directory = Path(directory)
    result = json.loads((directory / "before_and_after.json").read_text())
    summary = result["summary"]
    stages = ("clean", "before", "after", "reverted")
    if summary["selected_edit"] is not None:
        controller_stage = "After controller"
    else:
        controller_stage = "After reverted trial" if result.get("trials") else "After abstention"
    labels = ("Original", "Damaged", controller_stage, "Restored")
    colors = ("#355e75", "#b7513b", "#18806c", "#75879e")
    heldout = [result[stage]["heldout"] for stage in stages]
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    accuracy = [mean(row["correct"] for row in rows) * 100 for rows in heldout]
    bars = axes[0].bar(labels, accuracy, color=colors, width=0.68)
    axes[0].bar_label(bars, labels=[f"{sum(row['correct'] for row in rows)}/{len(rows)}" for rows in heldout], padding=3)
    axes[0].set(ylim=(0, 109), ylabel="Expected completion preferred (%)", title="Held-out continuation accuracy")
    axes[0].tick_params(axis="x", labelrotation=14)
    for index, prompt in enumerate(heldout[0]):
        axes[1].plot(labels, [rows[index]["margin"] for rows in heldout], marker="o", label=prompt["case"])
    axes[1].axhline(0, color="#52606d", linestyle="--", linewidth=0.8)
    axes[1].set(ylabel="Expected minus foil (mean log p / token)", title="Change on each held-out prompt")
    axes[1].tick_params(axis="x", labelrotation=14)
    axes[1].legend(ncol=2, fontsize=7, frameon=False)
    figure.suptitle("Blind weight-fault repair · Qwen3.5-2B-Base")
    save_figure(figure, directory, "pilot_behavior")

    trials = [json.loads(line) for line in (directory / "decision_trace.jsonl").read_text().splitlines()]
    patches = [row for row in trials if row["event"] == "weight_edit_applied"]
    if patches:
        figure, axis = plt.subplots(figsize=(8, 3.8), layout="constrained")
        for i, row in enumerate(patches):
            change = row["weight_change"]
            edit = row["edit"]
            axis.plot((i - 0.16, i + 0.16), (change["l2_before"], change["l2_after"]),
                      "o-", color=colors[2], linewidth=2)
            axis.annotate(f"{change['changed_entries']:,} entries changed\n×{edit['factor']:g}",
                          (i + 0.16, change["l2_after"]), xytext=(8, 7), textcoords="offset points", fontsize=9)
        axis.set_xticks(range(len(patches)), [f"Trial {p['attempt']}\nLayer {p['edit']['layer']}, row {p['edit']['row']}"
                                             for p in patches])
        axis.margins(x=0.55, y=0.2)
        axis.set(ylabel="Weight row L2 norm", title="Actual down-projection updates (before → after)")
        save_figure(figure, directory, "pilot_weight_changes")

    edit = summary["selected_edit"]
    recovery = summary["fraction_of_margin_error_recovered"]
    manifest = json.loads((directory / "manifest.json").read_text())
    controller = manifest["controller"]["repo"]
    lines = ["# Planted weight-fault pilot", "", f"Qwen3.5-2B-Base was the target and `{controller}` was the controller.", "",
             "| Stage | Held-out expected answer preferred |", "|---|---:|"]
    lines.extend(f"| {label} | {sum(r['correct'] for r in rows)}/{len(rows)} |" for label, rows in zip(labels, heldout, strict=True))
    lines.extend(["", f"**Outcome** `{summary['status']}`. {len(patches)} trial edit(s) applied."])
    if any(row["event"] == "abstained" for row in trials):
        lines.append("The controller selected abstention. The evaluator removed the planted fault and verified exact restoration.")
    if edit is not None:
        change = summary["weight_change"]
        lines.append(f"The controller selected layer {edit['layer']}, `{edit['tensor']}`, row {edit['row']}, and a multiplier of {edit['factor']:g}. "
                     f"It changed {change['changed_entries']:,} of {change['row_entries']:,} row entries. "
                     f"Row L2 norm went from {change['l2_before']:.4f} to {change['l2_after']:.4f}.")
    if recovery is not None:
        lines.append(f"Fraction of the planted fault's held-out margin shift recovered: {recovery:.1%}.")
    lines.extend(["", "This report covers the controlled fault. The published benchmark is scored in a separate run.", ""])
    (directory / "report.md").write_text("\n".join(lines))


def report_counterfact(directory):
    directory = Path(directory)
    output = json.loads((directory / "benchmark.json").read_text())
    summary = output["summary"]
    edits = [case for case in output["cases"] if case["weight_change"]]
    after_label = "After controller" if edits else "After abstention"
    measures = {"rewrite": "Rewrite", "paraphrases": "Paraphrases", "neighbors": "Neighbors",
                "counterfact_plus": "CounterFact+\nneighbors"}
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    x = list(range(len(measures)))
    for stage, label, offset, color in (("before", "Original", -0.18, "#355e75"),
                                         ("after", after_label, 0.18, "#18806c")):
        values = [100 * summary[stage][key] for key in measures]
        bars = axes[0].bar([i + offset for i in x], values, width=0.33, color=color, label=label)
        axes[0].bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    axes[0].set_xticks(x, measures.values())
    axes[0].set(ylim=(0, 110), ylabel="Pairwise success (%)", title="Original versus controller outcome")
    axes[0].legend(frameon=False)
    for case in output["cases"]:
        before = mean(p["margin"] for p in case["before"]["paraphrases"])
        after = mean(p["margin"] for p in case["after"]["paraphrases"])
        axes[1].plot((0, 1), (before, after), "o-", linewidth=1.0, alpha=0.8,
                     color="#18806c" if after > before else "#b7513b" if after < before else "#61758a")
        if edits and len(output["cases"]) <= 12:
            axes[1].annotate(str(case["case_id"]), (1, after), xytext=(6, 0), textcoords="offset points", fontsize=7)
    axes[1].set_xticks((0, 1), ("Original", after_label))
    axes[1].set(xlim=(-0.12, 1.23), ylabel="New minus old (mean log p / token)", title="Paraphrase change by edit case")
    axes[1].axhline(0, color="#52606d", linestyle="--", linewidth=0.8)
    figure.suptitle(f"Published CounterFact records · {summary['eligible_cases']} eligible cases")
    save_figure(figure, directory, "counterfact_before_after")

    if not edits:
        # Show the actual decision probabilities when no tensor delta was applied.
        events = [json.loads(line) for line in (directory / "decision_trace.jsonl").read_text().splitlines()]
        case_id = None
        first_choices = {}
        for event in events:
            if event["event"] == "counterfact_case_started":
                case_id = event["case_id"]
            elif event["event"] == "decision_response" and case_id not in first_choices:
                first_choices[case_id] = event["response"]["answers"]["edit"]["probabilities"]
        figure, axis = plt.subplots(figsize=(8, 5.3), layout="constrained")
        cases = [case["case_id"] for case in output["cases"]]
        abstain, strongest = [], []
        for case_id in cases:
            probabilities = first_choices[case_id]
            abstain.append(probabilities["abstain"] * 100)
            strongest.append(max((p * 100, int(key)) for key, p in probabilities.items() if key != "abstain"))
        y = list(range(len(cases)))
        axis.hlines(y, [p for p, _ in strongest], abstain, color="#aebbc6", linewidth=1.5)
        axis.scatter(abstain, y, color="#355e75", label="Abstain", zorder=3)
        axis.scatter([p for p, _ in strongest], y, color="#b7513b", label="Highest-ranked layer", zorder=3)
        axis.set_yticks(y, [f"{case_id} · layer {layer}" for case_id, (_, layer) in zip(cases, strongest, strict=True)])
        axis.invert_yaxis()
        axis.set(xlabel="Controller option probability (%)", ylabel="CounterFact case and highest-ranked layer",
                 xlim=(0, max(abstain) * 1.12), title=f"d1-Omni abstained on {len(cases)} of {len(cases)} cases")
        axis.legend(frameon=False)
        save_figure(figure, directory, "counterfact_decisions")

    if edits:
        labels = [f"{case['case_id']} · L{case['edit']['layer']}" for case in edits]
        figure, axes = plt.subplots(1, 2, figsize=(10, max(3.2, 0.36 * len(edits) + 1.5)), layout="constrained")
        axes[0].barh(labels, [100 * c["weight_change"]["relative_delta_l2"] for c in edits], color="#18806c")
        axes[0].set(xlabel="Relative weight-matrix L2 change (%)", title="Size of the applied edit")
        axes[1].barh(labels, [mean(c["counterfact_plus_kl"]) for c in edits], color="#59678c")
        axes[1].set(xlabel="Mean KL(original ∥ updated), nats", title="CounterFact+ neighborhood shift")
        save_figure(figure, directory, "counterfact_weight_changes")

    lines = ["# CounterFact benchmark slice", "", f"Evaluated {summary['eligible_cases']} eligible cases from "
             f"the published CounterFact dataset. Applied {summary['applied_edits']} d1-constructed edits.", "",
             f"| Metric | Original | {after_label} |", "|---|---:|---:|"]
    for key, label in measures.items():
        lines.append(f"| {label.replace(chr(10), ' ')} | {summary['before'][key]:.1%} | {summary['after'][key]:.1%} |")
    lines += ["", f"Mean CounterFact+ neighborhood KL: **{summary['counterfact_plus_mean_kl']:.6g} nats**."]
    if edits:
        lines += ["", "| Case | Tensor | Key position | Direction | Gain | Changed entries | Relative L2 |",
                  "|---|---|---|---|---:|---:|---:|"]
    else:
        lines += ["", "The controller abstained on every case, so the original checkpoint supplied both scores."]
    for case in edits:
        edit, change = case["edit"], case["weight_change"]
        lines.append(f"| {case['case_id']} | layer {edit['layer']} `{edit['tensor']}` | {edit['key_position']} | "
                     f"{edit['direction']} | {edit['gain']:g} | "
                     f"{change['changed_entries']:,} / {change['entries']:,} | {change['relative_delta_l2']:.3%} |")
    lines.extend(["", "These scores describe the seeded sample and its eligibility criteria.", ""])
    (directory / "report.md").write_text("\n".join(lines))


def report_supervised(directory):
    directory = Path(directory)
    result = json.loads((directory / "supervised_results.json").read_text())
    summaries = result["test"]
    names = {"current_q8": "Current Q8", "untrained_native": "Untrained native",
             "supervised_native_scorer": "Trained native scorer", "max_observed_gain": "Measured-gain rule"}
    labels = list(names.values())
    values = [summaries[key] for key in names]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.1), layout="constrained")
    colors = ("#355e75", "#75879e", "#18806c", "#b7513b")
    row_hits = [row["exact_row"] for row in values]
    case_count = values[0]["fault_cases"]
    bars = axes[0].barh(labels, row_hits, color=colors)
    axes[0].bar_label(bars, labels=[f"{hits}/{case_count}" for hits in row_hits], padding=4)
    axes[0].set(xlim=(0, case_count + 1), xlabel="Correct fault rows", title="Localization on fresh fault layers")
    axes[0].invert_yaxis()
    recovery = [row["transfer_margin_recovery"] * 100 for row in values]
    bars = axes[1].barh(labels, recovery, color=colors)
    axes[1].bar_label(bars, fmt="%.1f%%", padding=4)
    axes[1].set(title="Held-out answer recovery", xlabel="Mean margin error recovered (%)")
    axes[1].margins(x=0.22)
    axes[1].invert_yaxis()
    save_figure(figure, directory, "supervised_comparison")

    fit = result["training"]
    history = fit["history"]
    figure, axis = plt.subplots(figsize=(7, 4.1), layout="constrained")
    axis.plot([row["epoch"] for row in history], [row["train_loss"] for row in history],
              color="#355e75", label="Training")
    axis.plot([0] + [row["epoch"] for row in history],
              [fit["initial_validation_loss"]] + [row["validation_loss"] for row in history],
              color="#18806c", label="Validation")
    axis.axvline(fit["best_epoch"], color="#75879e", linestyle="--", label="Saved checkpoint")
    axis.set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Supervised d1-Omni option scorer")
    axis.legend(frameon=False)
    save_figure(figure, directory, "supervised_training")

    report = ["# Supervised d1-Omni evaluation", "",
              f"Trained {fit['trainable_parameters']:,} parameters in the native option scorer. "
              "The encoder and upstream decision layers were frozen. The validation split chose the checkpoint.", "",
              "| Controller | Best-label choices | Exact fault row | Exact inverse | Left clean model alone | Transfer margin recovered |",
              "|---|---:|---:|---:|---:|---:|"]
    for key, name in names.items():
        s = summaries[key]
        report.append(f"| {name} | {s['label_correct']}/{s['cases']} | {s['exact_row']}/{s['fault_cases']} | "
                      f"{s['exact_inverse']}/{s['fault_cases']} | {s['clean_no_edit']}/{s['clean_cases']} | "
                      f"{s['transfer_margin_recovery']:.1%} |")
    report.extend(["", "The test cases use new Qwen fault layers and separate transfer prompts. "
                   "They test single-row amplification faults and clean controls. Each reported action was actually evaluated on Qwen. "
                   "The training and validation labels used separate evaluator prompts.", ""])
    (directory / "supervised_report.md").write_text("\n".join(report))


def report_varied_supervised(directory):
    directory = Path(directory)
    result = json.loads((directory / "varied_supervised_results.json").read_text())
    names = {"current_q8": "Current Q8", "untrained_native": "Untrained native",
             "previous_scorer": "First trained scorer", "varied_scorer": "Varied-case scorer",
             "measured_gain_rule": "Measured-gain rule"}
    colors = {"current_q8": "#355e75", "untrained_native": "#75879e", "previous_scorer": "#735d87",
              "varied_scorer": "#18806c", "measured_gain_rule": "#b7513b"}
    names = {key: label for key, label in names.items() if key in result["test"]}
    systems = [result["test"][key] for key in names]
    labels = list(names.values())
    palette = [colors[key] for key in names]
    kinds = {"repair": "Repairable fault", "clean": "Intact Qwen", "no_help": "Damaged, no useful edit"}
    figure, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), sharey=True, layout="constrained")
    for axis, (key, name) in zip(axes, kinds.items(), strict=True):
        tallies = [row["by_kind"][key] for row in systems]
        sizes = [tally["policy_correct"] for tally in tallies]
        totals = [tally["n"] for tally in tallies]
        bars = axis.barh(labels, sizes, color=palette)
        axis.bar_label(bars, labels=[f"{done}/{total}" for done,total in zip(sizes,totals,strict=True)], padding=4)
        axis.set(xlim=(0, max(totals) + 1.4), xlabel="Correct actions", title=name)
    axes[0].invert_yaxis()
    figure.suptitle("d1-Omni on fresh Qwen cases")
    save_figure(figure, directory, "varied_supervised_comparison")

    training = result["training"]
    figure, axis = plt.subplots(figsize=(7.7, 4.0), layout="constrained")
    for sweep in training["sweeps"]:
        values = sweep["epochs"]
        axis.plot([0] + [row["epoch"] for row in values],
                  [training["initial_validation"]["macro_action_accuracy"]] + [row["macro_action_accuracy"] for row in values],
                  label=f"Learning rate {sweep['learning_rate']:g}", marker=".", linewidth=1)
    winner=training["winner"]
    axis.scatter([winner["epoch"]],[winner["validation"]["macro_action_accuracy"]],
                 color="#18806c", s=80, marker="D", label="Saved scorer", zorder=3)
    axis.set(xlabel="Epoch", ylabel="Mean accuracy across case types", ylim=(0,1.03),
             title="Validation used for checkpoint selection")
    axis.legend(frameon=False)
    save_figure(figure, directory, "varied_supervised_validation")

    report=["# Varied-case supervised comparison","",
            "The same evaluated actions were offered to each controller. Hidden labeling and guard prompts determined "
            "which repairs qualified. Fault layers and prompt banks for the test cases were reserved before training.","",
            "| Controller | Useful repair | Left intact cases alone | Left unhelpful cases alone | Overall |",
            "|---|---:|---:|---:|---:|"]
    for name, summary in zip(labels, systems, strict=True):
        counts = summary["by_kind"]
        cells = [f"{counts[k]['policy_correct']}/{counts[k]['n']}" for k in kinds]
        report.append(f"| {name} | {' | '.join(cells)} | {summary['policy_correct']}/{summary['total']} |")
    report += ["", "No-help cases were damaged, and no offered edit met the predefined gain and guard criteria. "
               "The case ledger distinguishes cases where every candidate was flat or worse on the labeling prompts.", ""]
    (directory / "varied_supervised_report.md").write_text("\n".join(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    if (run / "benchmark.json").exists():
        report_counterfact(run)
    else:
        report_pilot(run)
