"""Report edit choices and locality on the prospective CounterFact holdout."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LABELS = {
    "original": "Original Qwen",
    "previous_raw": "Previous d1 alone",
    "previous_with_check": "Previous d1 + probe check",
    "measured_rule": "Measured-probe rule",
    "measured": "Retrained d1 · measured inputs",
    "projected": "Retrained d1 · projected inputs",
}


def render(run_dir):
    run_dir = Path(run_dir)
    result = json.loads((run_dir / "direct_results.json").read_text())
    models = result["models"]
    names = list(LABELS)
    n = models["original"]["n"]
    fig, (action, locality) = plt.subplots(1, 2, figsize=(13, 5),
                                           gridspec_kw={"width_ratios": [1.5, 1]}, layout="constrained")
    fig.suptitle("Can d1-Omni choose a CounterFact edit without a probe check?", fontsize=15)
    y = np.arange(len(names))
    left = np.zeros(len(names))
    for key, label, color in (
        ("strict", "Strict success", "#227d69"),
        ("harmed", "Edit damaged nearby facts", "#a7553e"),
        ("other", "Edit missed another criterion", "#c7a96b"),
        ("skip", "Skip", "#d9dee4"),
    ):
        counts = []
        for name in names:
            m = models[name]
            counts.append(m[key] if key in m else n - m["edited"] if key == "skip"
                          else m["edited"] - m["strict"] - m["harmed"])
        action.barh(y, counts, left=left, color=color, label=label)
        for yi, start, count in zip(y, left, counts, strict=True):
            if count:
                action.text(start + count / 2, yi, str(count), ha="center", va="center", fontsize=10,
                            color="white" if key in ("strict", "harmed") else "#20252b")
        left += counts
    action.set_yticks(y, [LABELS[name] for name in names])
    action.invert_yaxis()
    action.set(xlabel="Fresh CounterFact cases", xlim=(0, n))
    action.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    before = 100 * models["original"]["blind_neighborhood_score"]
    for yi, name in zip(y, names, strict=True):
        after = 100 * models[name]["blind_neighborhood_score"]
        locality.hlines(yi, min(before, after), max(before, after), color="#a3b0bc", linewidth=2)
        locality.plot(after, yi, "o", color="#305977")
        locality.annotate(f"{after:.1f}%", (after, yi), xytext=(6, 0), textcoords="offset points", va="center")
    locality.axvline(before, linestyle="--", color="#65788a", linewidth=1)
    locality.set(xlabel="Unseen neighbor accuracy (%)", xlim=(0, 107), ylim=action.get_ylim())
    locality.set_yticks([])
    locality.grid(axis="x", alpha=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(run_dir / f"direct_counterfact_comparison.{ext}", dpi=170)
    plt.close(fig)
    lines = [
        "# Gate-free CounterFact experiment", "",
        "The model chooses edit or skip from its own scores. The measured-input version receives pilot results. "
        "The projected-input version receives pre-edit scores and weight-factor information only. "
        "Both versions use the same six real rank-one proposals and one skip option.", "",
        f"The fresh test contains {n} benchmark subjects. "
        f"A strict edit was available for {result['strict_candidate_available']} subjects.", "",
        "A strict success changes the canonical answer and the unseen paraphrase to the requested answer "
        "and preserves every previously correct unseen neighbor. "
        "An edit counts as harmful when it loses at least one previously correct unseen neighbor.", "",
        "| Selector | Chose to edit | Strict successes | Harmful edits | Neighbor accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in names:
        m = models[name]
        lines.append(f"| {LABELS[name]} | {m['edited']}/{n} | {m['strict']}/{n} | {m['harmed']} | "
                     f"{m['blind_neighborhood_score']:.1%} |")
    lines.extend(["", "## Successful edits selected by retrained d1-Omni", "",
                  "| Input | Case | Subject | Layer | Scale | Unseen margin before → after |",
                  "|---|---:|---|---:|---:|---:|"])
    rows = {c["case_id"]: c for c in map(json.loads, (run_dir / "fresh_counterfact.jsonl").read_text().splitlines())}
    for name in ("measured", "projected"):
        for chosen in models[name]["cases"]:
            if chosen["strict_new_fact"]:
                c = rows[chosen["case_id"]]
                a = c["candidates"][chosen["choice"]]
                before = c["before"]["blind_paraphrases"][0]["margin"]
                after = a["scores"]["blind_paraphrases"][0]["margin"]
                lines.append(f"| {name} | {c['case_id']} | {c['subject']} | {a['layer']} | {a['strength']:.2f} | "
                             f"{before:+.2f} → {after:+.2f} |")
    (run_dir / "direct_counterfact_report.md").write_text("\n".join(lines) + "\n")
