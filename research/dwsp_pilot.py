"""Run and log one blind, reversible weight-repair session."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

import torch

from dwsp_models import CONTROLLER, MODEL_DIR, PROJECT_DIR, TARGET, GPUModels, largest_entry_changes

PROBES = (
    ("probe-01", "The capital of France is", " Paris", " Berlin"),
    ("probe-02", "Two plus two equals", " four", " five"),
    ("probe-03", "Humans breathe in oxygen and breathe out carbon", " dioxide", " monoxide"),
    ("probe-04", "The chemical symbol for gold is", " Au", " Ag"),
    ("probe-05", "The tallest land animal is the", " giraffe", " zebra"),
    ("probe-06", "The freezing point of water in Celsius is", " zero", " ten"),
)
HELDOUT = (
    ("held-01", "The planet closest to the Sun is", " Mercury", " Mars"),
    ("held-02", "An adult human normally has two", " lungs", " hearts"),
    ("held-03", "The largest planet in the Solar System is", " Jupiter", " Neptune"),
    ("held-04", "The capital of Italy is", " Rome", " Madrid"),
    ("held-05", "The next prime number after three is", " five", " six"),
    ("held-06", "Honey is produced by", " bees", " ants"),
    ("held-07", "William Shakespeare wrote Romeo and", " Juliet", " Jane"),
    ("held-08", "The largest ocean on Earth is the", " Pacific", " Atlantic"),
)


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def log_event(run_dir, event, **details):
    record = {"utc": datetime.now(timezone.utc).isoformat(), "event": event, **details}
    with (run_dir / "decision_trace.jsonl").open("a") as trace:
        trace.write(json.dumps(record, allow_nan=False) + "\n")


def ask_ordered(models, run_dir, state, instruction, options, **context):
    # Record supplied evidence before the call, including requests that fail.
    log_event(run_dir, "decision_request", state=state, instruction=instruction,
              options=list(options.items()), **context)
    started = perf_counter()
    request, response = models.choose(state, instruction, options)
    log_event(run_dir, "decision_response", request=request, response=response,
              wall_seconds=round(perf_counter() - started, 3), **context)
    answer = response["answers"]["edit"]
    if answer["choice"] not in options:
        raise ValueError(f"Controller returned an unknown choice: {answer['choice']!r}")
    return answer


def question(models, run_dir, rng, state, instruction, options):
    criteria = dict(rng.sample(list(options.items()), len(options)))
    return ask_ordered(models, run_dir, state, instruction, criteria)["choice"]


def average_choices(models, run_dir, stage, state, instruction, options, targets):
    """Give every candidate each option position and average the native probabilities."""
    criteria = list(options.items())
    responses = []
    for rotation in range(len(criteria)):
        order = criteria[rotation:] + criteria[:rotation]
        answer = ask_ordered(models, run_dir, state, instruction, dict(order), stage=stage, rotation=rotation)
        responses.append(answer)
    averaged = {label: mean(answer["probabilities"][label] for answer in responses) for label in options}
    choice = max(averaged, key=averaged.__getitem__)
    log_event(run_dir, "order_averaged_decision", stage=stage, targets=targets, probabilities=averaged,
              choices=[answer["choice"] for answer in responses], choice=choice, selected=targets[choice])
    return choice


def summarize(clean, observed):
    if [row["case"] for row in clean] != [row["case"] for row in observed]:
        raise ValueError("Before and after scores must refer to the same prompts in the same order.")
    error = [abs(a["margin"] - b["margin"]) for a, b in zip(clean, observed, strict=True)]
    return {
        "two_choice_accuracy": mean(row["correct"] for row in observed),
        "mean_absolute_margin_shift_from_clean": mean(error),
        "max_absolute_margin_shift_from_clean": max(error),
    }


def probe_view(scores):
    return [{"prompt": row["prefix"], "preferred": row["expected"] if row["correct"] else row["foil"],
             "expected": row["expected"], "expected_vs_foil_margin": round(row["margin"], 3)}
            for row in scores]


def layer_observations(models):
    observations = {}
    for layer in range(len(models.layers())):
        norms = models.row_norms(layer)
        q95 = max(float(torch.quantile(norms, 0.95)), 1e-8)
        top = norms.topk(2).values.tolist()
        observations[layer] = {"max_norm": round(top[0], 4), "second_norm": round(top[1], 4),
                               "q95_norm": round(q95, 4), "max_over_q95": round(top[0] / q95, 2)}
    return observations


def choose_edit(models, run_dir, rng, probes, previous_trial):
    observations = layer_observations(models)
    options = {f"layer_{index}": f"Inspect the down projection of decoder layer {index}"
               for index in observations}
    options["abstain"] = "Leave the model as observed because there is insufficient evidence"
    state = {"goal": "Repair an unlocalized fault in a feed-forward down projection.",
             "layer_weight_row_norms": observations, "behavior_probes": probe_view(probes),
             "previous_reverted_trial": previous_trial}
    layer_choice = question(models, run_dir, rng, state,
                            "Which layer should you inspect for an anomalous weight row?", options)
    if layer_choice == "abstain":
        return None
    layer = int(layer_choice.removeprefix("layer_"))
    norms = models.row_norms(layer)
    top = norms.topk(8)
    row_stats = {f"row_{index}": round(value, 4)
                 for index, value in zip(top.indices.tolist(), top.values.tolist(), strict=True)}
    state = {"layer": layer, "tensor": "mlp.down_proj.weight",
             "layer_statistics": observations[layer], "rows_l2_norm": row_stats,
             "behavior_probes": probe_view(probes), "previous_reverted_trial": previous_trial}
    row_options = {key: f"Select this weight row (L2 norm {value})" for key, value in row_stats.items()}
    row_options["abstain"] = "Leave the tensor unchanged"
    row_choice = question(models, run_dir, rng, state,
                          "Which specific weight row should receive the repair?", row_options)
    if row_choice == "abstain":
        return None
    state["selected_row"] = row_choice
    scale_options = {f"scale_{divisor}": f"Multiply selected row by 1/{divisor}; projected norm "
                     f"{row_stats[row_choice] / divisor:.4f}" for divisor in (2, 4, 8, 16, 32, 64, 128, 256)}
    scale_options |= {"zero": "Set this entire row to zero", "abstain": "Keep the row unchanged"}
    scale = question(models, run_dir, rng, state,
                     "Choose the weight operation that repairs the suspected fault while preserving behavior.",
                     scale_options)
    if scale == "abstain":
        return None
    return {"layer": layer, "row": int(row_choice.removeprefix("row_")),
            "tensor": "mlp.down_proj.weight", "operation": "multiply_row",
            "factor": 0.0 if scale == "zero" else 1 / int(scale.removeprefix("scale_"))}



def diagnostic_row_effect(models, layer, row, baseline, factor=0.5):
    """Measure development response to scaled row output without writing a weight."""
    projection = models.layers()[layer].mlp.down_proj
    if projection.bias is not None:
        raise ValueError("The row output intervention requires a bias-free down projection.")

    def scale_row_output(_, __, output):
        output[..., row].mul_(factor)

    hook = projection.register_forward_hook(scale_row_output)
    try:
        scores = models.score(PROBES)
    finally:
        hook.remove()
    shifts = [after["margin"] - before["margin"] for before, after in zip(baseline, scores, strict=True)]
    return {"mean_development_margin_gain": round(mean(shifts), 4),
            "development_prompts_improved": sum(delta > 0 for delta in shifts)}


def choose_edit_from_ranked_evidence(models, run_dir, rng, probes, previous_trial, *, causal=False):
    """Shortlist weight outliers using only the currently observed tensors."""
    observations = layer_observations(models)
    ranked = sorted(observations, key=lambda layer: (
        -observations[layer]["max_norm"] / max(observations[layer]["second_norm"], 1e-8), layer
    ))
    candidates = []
    for layer in ranked[:4]:
        stats = observations[layer]
        gap = stats["max_norm"] / max(stats["second_norm"], 1e-8)
        candidates.append({"layer": layer, "largest_row_l2": stats["max_norm"],
                           "next_row_l2": stats["second_norm"], "largest_to_next": round(gap, 2)})
        if causal:
            largest_row = int(models.row_norms(layer).argmax())
            effect = diagnostic_row_effect(models, layer, largest_row, probes)
            candidates[-1].update(effect)
    state = {
        "task": "Find a single abnormally amplified row in an MLP down projection.",
        "how_to_read": "Compare the largest row with the next largest row in the same layer. "
                       "A ratio near one means the two rows have similar sizes. "
                       "A much higher ratio means one row stands apart from its peers.",
        "layers_scanned": len(observations), "largest_gaps_first": candidates,
        "previous_reverted_trial": previous_trial,
    }
    layer_options = {
        f"layer_{c['layer']}": f"Inspect layer {c['layer']}. Largest row {c['largest_row_l2']:.3f}; "
                               f"next row {c['next_row_l2']:.3f}; gap {c['largest_to_next']:.2f} times."
        for c in candidates
    }
    layer_instruction = "Which layer has the clearest isolated large row worth inspecting?"
    if causal:
        state["test"] = ("For each listed layer, the largest row's output was temporarily halved during "
                         "the same six development prompts. A positive margin gain moves expected answers above foils.")
        for candidate in candidates:
            key = f"layer_{candidate['layer']}"
            gain = candidate["mean_development_margin_gain"]
            layer_options[key] += f" Mean development margin changed by {gain:+.4f} when tested."
        layer_instruction = "Which layer should receive one reversible trial based on the measured development gains?"
    else:
        layer_options["abstain"] = "End the trial without inspecting a layer."
    selected = question(models, run_dir, rng, state, layer_instruction, layer_options)
    if selected == "abstain":
        return None
    layer = int(selected.removeprefix("layer_"))
    norms = models.row_norms(layer)
    top = norms.topk(8)
    peer_median = max(float(torch.quantile(top.values[1:], 0.5)), 1e-8)
    rows = {f"row_{index}": round(value, 4)
            for index, value in zip(top.indices[:4].tolist(), top.values[:4].tolist(), strict=True)}
    row_state = {
        "task": "Identify the row whose size is consistent with accidental amplification.",
        "layer": layer, "tensor": "mlp.down_proj.weight",
        "other_large_rows_median_l2": round(peer_median, 4),
        "rows": [{"row": key, "l2": value, "times_peer_median": round(value / peer_median, 2)}
                 for key, value in rows.items()],
    }
    row_options = {key: f"Trial on {key}. Size {value:.3f}, or {value / peer_median:.2f} times the peer median."
                   for key, value in rows.items()}
    row_instruction = "Which row should receive a temporary scale correction?"
    if causal:
        row_state["diagnostic"] = {}
        for key in rows:
            effect = diagnostic_row_effect(models, layer, int(key.removeprefix("row_")), probes)
            row_state["diagnostic"][key] = effect
            row_options[key] += f" Mean development margin gain when its output was halved: {effect['mean_development_margin_gain']:+.4f}."
        row_instruction = "Which row gives the strongest evidence that scaling it down will improve the expected answers?"
    else:
        row_options["abstain"] = "End the trial without editing a row."
    row_choice = question(models, run_dir, rng, row_state, row_instruction, row_options)
    if row_choice == "abstain":
        return None
    before = rows[row_choice]
    scale_state = {
        "layer": layer, "row": row_choice, "current_row_l2": before,
        "typical_large_peer_l2": round(peer_median, 4),
        "peer_range_l2": [round(float(top.values[-1]), 4), round(float(top.values[1]), 4)],
        "goal": "Shrink the suspected amplified row to a size near its large peer rows while preserving its direction.",
        "development_prompts": probe_view(probes),
    }
    scale_options = {}
    for divisor in (2, 4, 8, 16, 32, 64, 128, 256):
        projected = before / divisor
        scale_options[f"scale_{divisor}"] = (
            f"Divide the row by {divisor}. Projected L2 {projected:.3f}, "
            f"or {projected / peer_median:.2f} times the typical large peer."
        )
    scale_options["zero"] = "Zero the row. Projected L2 is zero and its direction is lost."
    if not causal:
        scale_options["abstain"] = "Keep the row at its current size without trying an edit."
    scale = question(models, run_dir, rng, scale_state,
                     "Which reversible operation brings this row closest to the typical large peer size?", scale_options)
    if scale == "abstain":
        return None
    return {"layer": layer, "row": int(row_choice.removeprefix("row_")), "tensor": "mlp.down_proj.weight",
            "operation": "multiply_row", "factor": 0.0 if scale == "zero" else 1 / int(scale.removeprefix("scale_"))}


def effect_description(gain):
    if gain >= 0.2:
        return "large improvement"
    if gain > 0:
        return "small improvement"
    if gain < 0:
        return "worse answers"
    return "no change"


def compact_diagnostic_description(gap, gain):
    size = "One row is extremely oversized" if gap >= 10 else "No extreme size gap"
    effect = {"large improvement": "answers improved strongly", "small improvement": "answers improved slightly",
              "worse answers": "answers got worse", "no change": "answers were unchanged"}[effect_description(gain)]
    return f"{size} ({gap:.1f} times the next row). After halving its output, {effect} ({gain:+.3f})."


def select_by_measured_effect(models, run_dir, stage, targets, measurements):
    details = {}
    for label, result in measurements.items():
        gain = result["mean_development_margin_gain"]
        details[label] = f"{effect_description(gain).capitalize()} in answer quality ({gain:+.3f})."
    expected_best = max(measurements, key=lambda label: measurements[label]["mean_development_margin_gain"])
    log_event(run_dir, "diagnostic_evidence", stage=stage, targets=targets, measurements=measurements,
              largest_measured_gain=targets[expected_best])
    state = "An intervention was run on six test prompts for each candidate. Larger gains are better."
    instruction = "Which candidate improved the test answers the most?"
    return average_choices(models, run_dir, stage, state, instruction, details, targets)


def choose_edit_from_compact_evidence(models, run_dir, probes, *, measured_effect_only=False):
    observations = layer_observations(models)
    ranked = sorted(observations, key=lambda layer: (
        -observations[layer]["max_norm"] / max(observations[layer]["second_norm"], 1e-8), layer
    ))
    layer_choices = {label: layer for label, layer in zip("ABCD", ranked[:4], strict=True)}
    layer_descriptions = {}
    layer_measurements = {}
    for label, layer in layer_choices.items():
        stats = observations[layer]
        largest = int(models.row_norms(layer).argmax())
        result = diagnostic_row_effect(models, layer, largest, probes)
        gap = stats["max_norm"] / max(stats["second_norm"], 1e-8)
        layer_descriptions[label] = compact_diagnostic_description(gap, result["mean_development_margin_gain"])
        layer_measurements[label] = {**result, "row_tested": largest, "outlier_ratio": round(gap, 2)}

    state = ("An accidentally amplified weight row is suspected. Test a row only when it is extremely "
             "oversized and reducing its output improves expected answers. The reported changes measure "
             "expected answers versus foils.")
    instruction = "Which candidate shows both an extreme weight-size gap and a clear improvement after its output was reduced?"
    if measured_effect_only:
        layer_label = select_by_measured_effect(models, run_dir, "layer", layer_choices, layer_measurements)
    else:
        layer_label = average_choices(models, run_dir, "layer", state, instruction, layer_descriptions, layer_choices)
    layer = layer_choices[layer_label]

    top = models.row_norms(layer).topk(8)
    weights = dict(zip(top.indices.tolist(), top.values.tolist(), strict=True))
    peer = max(float(torch.quantile(top.values[1:], 0.5)), 1e-8)
    row_choices = dict(zip("ABCD", top.indices[:4].tolist(), strict=True))
    row_descriptions = {}
    row_measurements = {}
    for label, row in row_choices.items():
        effect = diagnostic_row_effect(models, layer, row, probes)
        row_descriptions[label] = compact_diagnostic_description(
            weights[row] / peer, effect["mean_development_margin_gain"]
        ).replace("times the next row", "times typical large peers")
        row_measurements[label] = {**effect, "row_l2": weights[row], "peer_l2": peer}
    if measured_effect_only:
        row_label = select_by_measured_effect(models, run_dir, "row", row_choices, row_measurements)
    else:
        row_label = average_choices(models, run_dir, "row", state, instruction, row_descriptions, row_choices)
    row = row_choices[row_label]

    # Compare four candidate multipliers around the measured peer-size reference.
    divisors = sorted((2, 4, 8, 16, 32, 64, 128, 256), key=lambda divisor: (
        abs(math.log(max(weights[row] / divisor, 1e-8) / peer)), divisor
    ))[:4]
    scale_choices = dict(zip("ABCD", sorted(divisors), strict=True))
    if measured_effect_only:
        scale_measurements = {
            label: {**diagnostic_row_effect(models, layer, row, probes, factor=1 / divisor),
                    "result_to_peer_ratio": round(weights[row] / divisor / peer, 4)}
            for label, divisor in scale_choices.items()
        }
        scale_label = select_by_measured_effect(models, run_dir, "scale", scale_choices, scale_measurements)
    else:
        descriptions = {}
        for label, divisor in scale_choices.items():
            ratio = weights[row] / divisor / peer
            match = "near the reference size" if 0.67 <= ratio <= 1.5 else "too small" if ratio < 0.67 else "too large"
            descriptions[label] = f"The resulting row would be {match}: {ratio:.2f} times the peer size."
        scale_state = "The suspected amplified row should keep its pattern. A trial scales all its weights by the same positive factor."
        scale_instruction = "Which result returns the row closest to the normal size of its large peers?"
        scale_label = average_choices(models, run_dir, "scale", scale_state, scale_instruction, descriptions, scale_choices)
    return {"layer": layer, "row": row, "tensor": "mlp.down_proj.weight", "operation": "multiply_row",
            "factor": 1 / scale_choices[scale_label]}

def run_pilot(*, run_root=PROJECT_DIR / "runs", model_root=MODEL_DIR, seed=13, attempts=2, evidence="raw"):
    if evidence not in {"raw", "ranked", "causal", "compact", "measured-effects"}:
        raise ValueError(f"Unknown pilot evidence format: {evidence}")
    if attempts < 1:
        raise ValueError("The edit budget must include at least one attempt.")
    run_dir = Path(run_root) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%fZ")
    run_dir.mkdir(parents=True)
    rng = random.Random(seed)
    fault_rng = random.Random(seed)
    started = perf_counter()
    try:
        with GPUModels(model_root) as models:
            torch.cuda.reset_peak_memory_stats()
            manifest = {"pilot": "blind_planted_weight_fault", "seed": seed, "attempt_budget": attempts,
                        "target": TARGET, "controller": CONTROLLER, "dtype": str(models.dtype),
                        "evidence_format": evidence,
                        "gpu": models.details, "controller_runtime": models.controller_details,
                        "probe_count": len(PROBES), "heldout_count": len(HELDOUT)}
            save_json(run_dir / "manifest.json", manifest)
            log_event(run_dir, "started", manifest=manifest)
            clean_probes = models.score(PROBES)
            clean_heldout = models.score(HELDOUT)
            clean_count = len(models.layers())
            fault_layer = fault_rng.randrange(clean_count // 4, (3 * clean_count) // 4)
            fault_row = fault_rng.choice(models.row_norms(fault_layer).topk(8).indices.tolist())
            fault_factor = fault_rng.choice([32, 64, 128])
            original = models.scale_row(fault_layer, fault_row, fault_factor)
            final_edit = None
            final_weight_change = None
            undo_edit = None
            previous = None
            result = {"clean": {"probes": clean_probes, "heldout": clean_heldout}, "trials": []}
            try:
                # Held-out results go into the run files, never into decision state.
                fault_probes = models.score(PROBES)
                fault_heldout = models.score(HELDOUT)
                result["before"] = {"probes": fault_probes, "heldout": fault_heldout}
                save_json(run_dir / "before_and_after.json", result)
                for attempt in range(attempts):
                    if evidence == "raw":
                        edit = choose_edit(models, run_dir, rng, fault_probes, previous)
                    elif evidence in {"compact", "measured-effects"}:
                        edit = choose_edit_from_compact_evidence(
                            models, run_dir, fault_probes, measured_effect_only=evidence == "measured-effects"
                        )
                    else:
                        edit = choose_edit_from_ranked_evidence(
                            models, run_dir, rng, fault_probes, previous, causal=evidence == "causal"
                        )
                    if edit is None:
                        log_event(run_dir, "abstained", attempt=attempt + 1)
                        break
                    original_trial = models.scale_row(edit["layer"], edit["row"], edit["factor"])
                    undo_edit = (edit["layer"], edit["row"], original_trial)
                    updated_row = models.matrix(edit["layer"])[edit["row"]].cpu().float()
                    delta = updated_row - original_trial.float()
                    weight_change = {"row_entries": delta.numel(), "changed_entries": int(delta.count_nonzero()),
                                     "l2_before": float(original_trial.float().norm()),
                                     "l2_after": float(updated_row.norm()), "delta_l2": float(delta.norm()),
                                     "delta_max_abs": float(delta.abs().max()),
                                     "largest_entry_changes": largest_entry_changes(original_trial, updated_row, delta)}
                    log_event(run_dir, "weight_edit_applied", attempt=attempt + 1, edit=edit,
                              weight_change=weight_change)
                    edited_probes = models.score(PROBES)
                    feedback = {"edit": edit, "before": probe_view(fault_probes),
                                "after": probe_view(edited_probes)}
                    if evidence != "raw":
                        feedback["weight_change"] = {key: weight_change[key] for key in ("l2_before", "l2_after")}
                        feedback["development_summary"] = {
                            "correct_before": sum(row["correct"] for row in fault_probes),
                            "correct_after": sum(row["correct"] for row in edited_probes),
                            "mean_margin_change": round(mean(a["margin"] - b["margin"] for b, a in
                                                             zip(fault_probes, edited_probes, strict=True)), 4),
                        }
                    if evidence == "measured-effects":
                        dev = feedback["development_summary"]
                        gain = dev["mean_margin_change"]
                        trial_state = (
                            f"The reversible trial produced {effect_description(gain)} ({gain:+.3f}). "
                            f"Expected answers preferred: {dev['correct_before']} before, {dev['correct_after']} after."
                        )
                        actions = {"keep": "Keep the tested row correction for evaluation.",
                                   "stop": "Roll back the tested row correction."}
                        disposition = average_choices(
                            models, run_dir, "retention", trial_state,
                            "Which action is justified by the measured effect on the expected answers?", actions, actions,
                        )
                    else:
                        disposition = question(
                            models, run_dir, rng, feedback,
                            "Given the observed probe changes, should you keep this repair, try again, or stop?",
                            {"keep": "Keep this edit as the final patch", "retry": "Revert and try a different edit",
                             "stop": "Revert and stop without keeping a patch"},
                        )
                    # Held-out trial measurements stay outside the controller request.
                    result["trials"].append({"attempt": attempt + 1, "edit": edit, "weight_change": weight_change,
                                             "disposition": disposition, "probes": edited_probes,
                                             "heldout": models.score(HELDOUT)})
                    save_json(run_dir / "before_and_after.json", result)
                    if disposition == "keep":
                        final_edit = edit
                        final_weight_change = weight_change
                        break
                    models.restore_row(*undo_edit)
                    undo_edit = None
                    previous = feedback
                    log_event(run_dir, "trial_reverted", edit=edit, reason=disposition)
                    if disposition == "stop":
                        break
                result["after"] = {"probes": models.score(PROBES), "heldout": models.score(HELDOUT)}
            finally:
                try:
                    if undo_edit is not None:
                        models.restore_row(*undo_edit)
                finally:
                    models.restore_row(fault_layer, fault_row, original)
                    log_event(run_dir, "clean_weights_restored", bit_exact_rows=True)
            reverted = models.score(HELDOUT)
            result["reverted"] = {"heldout": reverted}
            baseline_shift = summarize(clean_heldout, fault_heldout)
            after_shift = summarize(clean_heldout, result["after"]["heldout"])
            restored_shift = summarize(clean_heldout, reverted)
            before_error = baseline_shift["mean_absolute_margin_shift_from_clean"]
            result["summary"] = {
                "status": "kept_edit" if final_edit is not None else "no_edit_kept",
                "clean_accuracy": mean(row["correct"] for row in clean_heldout),
                "before_vs_clean": baseline_shift, "after_vs_clean": after_shift,
                "reverted_vs_clean": restored_shift,
                "fraction_of_margin_error_recovered": (
                    1 - after_shift["mean_absolute_margin_shift_from_clean"] / before_error
                    if before_error > 1e-8 else None
                ),
                "selected_edit": final_edit,
                "weight_change": final_weight_change,
                "evaluator_fault": {"layer": fault_layer, "row": fault_row, "factor": fault_factor},
                "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
                "wall_seconds": round(perf_counter() - started, 2),
            }
            save_json(run_dir / "before_and_after.json", result)
            log_event(run_dir, "completed", summary=result["summary"])
    except BaseException as error:
        log_event(run_dir, "failed", error_type=type(error).__name__, message=str(error))
        raise
    return run_dir, result["summary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--evidence", choices=("raw", "ranked", "causal", "compact", "measured-effects"), default="raw")
    parser.add_argument("--models", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    directory, summary = run_pilot(model_root=args.models, seed=args.seed, attempts=args.attempts, evidence=args.evidence)
    print(directory)
    print(json.dumps(summary, indent=2))
