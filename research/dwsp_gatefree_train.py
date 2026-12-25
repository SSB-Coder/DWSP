"""Train d1-Omni to directly choose edits or skip on CounterFact."""
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import mean

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from dwsp_cf_experiment import subject_key
from dwsp_cf_train import cf_inputs, choose_with_preview, measured_rule, paired_strict_difference, summarize_test
from dwsp_models import MODEL_DIR
from dwsp_pilot import log_event, save_json
from dwsp_supervised import NATIVE, TEMPERATURE, native_features, predict

SEED = 14791
MODES = ("measured", "projected")
RATES = (0.0002, 0.0006)
EPOCHS = 32
CUTOFFS = (-1.0, -0.5, 0.0, 0.5, 1.0)


def projected_inputs(case, rotation):
    options = {}
    rows = []
    for index, candidate in enumerate(case["candidates"]):
        label = chr(ord("A") + index)
        if candidate["action"] == "none":
            options[label] = "Keep Qwen unchanged"
            continue
        strength = candidate["strength"]
        norm = candidate["key_norm"] * candidate["fitted_vector_norm"] * strength
        gate = candidate["fit_guard_max_gate"] * strength
        options[label] = f"Layer {candidate['layer']}, {candidate['position']} token, scale {strength:.2f}"
        rows.append(f"{label}: estimated weight-delta norm {norm:.3f}, nearby activation overlap {gate:.3f}.")
    baseline = case["before"]
    state = (
        f"Change {case['subject']} from {case['old']} to {case['new']}. "
        f"Before editing, Qwen's requested answer margin is {baseline['rewrite'][0]['margin']:+.2f} "
        f"on the original wording and {baseline['seen_paraphrase'][0]['margin']:+.2f} on a second wording. "
        "The options give proposed changes estimated from weight factors and original activations. "
        "Large overlap may affect nearby facts.\n" + "\n".join(rows)
    )
    labels = list(options)
    order = labels[rotation:] + labels[:rotation]
    question = {
        "type": "choice",
        "instructions": ("Choose the proposed weight edit most likely to change the answer on both "
                         "wordings and preserve nearby facts. Choose to keep Qwen unchanged when no edit is likely to work."),
        "criteria": {label: options[label] for label in order},
    }
    return state, question, [ord(label) - ord("A") for label in order]


def action_masks(cases):
    edit = torch.tensor([[o["action"] == "edit" for o in c["candidates"]] for c in cases])
    success = torch.tensor([[o["action"] == "edit" and o["metrics"]["strict_new_fact"]
                             for o in c["candidates"]] for c in cases])
    if not (edit.sum(dim=-1) == 6).all():
        raise ValueError("Expected six edit proposals plus one skip option")
    return edit, success


def edit_readout(logits, edit):
    """Estimate edit versus skip separately from the ranking of edit choices."""
    edit_logits = logits.masked_fill(~edit, float("-inf"))
    skip_logit = logits.masked_fill(edit, float("-inf")).amax(dim=-1)
    group_margin = edit_logits.logsumexp(dim=-1) - math.log(6) - skip_logit
    return group_margin, edit_logits


@torch.no_grad()
def readout(scorer, features, cases):
    scorer.eval()
    edit, _ = action_masks(cases)
    decisions = []
    for batch in features.split(8):
        scores = scorer(batch.cuda()).squeeze(-1).cpu() / TEMPERATURE
        decisions.append(scores)
    logits = torch.cat(decisions)
    gate, ranked = edit_readout(logits, edit[:, None, :])
    return (
        gate.mean(dim=1),
        ranked.softmax(dim=-1).mean(dim=1),
        (~edit).long().argmax(dim=-1),
    )


def choose(readout_values, cutoff):
    margin, edit_scores, skip = readout_values
    return torch.where(margin > cutoff, edit_scores.argmax(dim=-1), skip).tolist()


def evaluate(cases, picks):
    selected = [c["candidates"][p] for c, p in zip(cases, picks, strict=True)]
    strict = sum(o["metrics"]["strict_new_fact"] for o in selected)
    harmed = sum(o["metrics"]["blind_neighbors_lost"] > 0 for o in selected)
    lost = sum(o["metrics"]["blind_neighbors_lost"] for o in selected)
    edited = sum(o["action"] == "edit" for o in selected)
    false_skips = sum(o["action"] == "none" and any(a["metrics"]["strict_new_fact"] for a in c["candidates"])
                      for c, o in zip(cases, selected, strict=True))
    return {"strict": strict, "harmed": harmed, "lost": lost, "edited": edited, "false_skips": false_skips}


def fit(scorer, features, cases, run_dir, mode):
    edit, success = action_masks(cases)
    train = [i for i, case in enumerate(cases) if case["split"] != "validation"]
    dev = [i for i, case in enumerate(cases) if case["split"] == "validation"]
    dev_cases = [cases[i] for i in dev]
    eligible = success.any(dim=-1)
    class_counts = eligible[train].long().bincount(minlength=2).float()
    if not (class_counts > 0).all():
        raise ValueError("Training requires edit and skip examples")
    class_weights = (len(train) / (2 * class_counts)).cuda()
    initial = {k: v.detach().cpu().clone() for k, v in scorer.state_dict().items()}
    winner = best_score = weights = None
    history = []
    scorer.requires_grad_(True)
    for rate in RATES:
        rng = random.Random(SEED)
        torch.manual_seed(SEED)
        scorer.load_state_dict(initial)
        optimizer = torch.optim.AdamW(scorer.parameters(), lr=rate)
        for epoch in range(1, EPOCHS + 1):
            scorer.train()
            rng.shuffle(train)
            losses = []
            for start in range(0, len(train), 8):
                ids = train[start:start + 8]
                x = features[ids].cuda()
                yes = eligible[ids].repeat_interleave(x.shape[1]).cuda()
                can_edit = edit[ids].repeat_interleave(x.shape[1], dim=0).cuda()
                good = success[ids].repeat_interleave(x.shape[1], dim=0).cuda()
                logits = scorer(x).squeeze(-1).flatten(0, 1) / TEMPERATURE
                margin, rankings = edit_readout(logits, can_edit)
                gate_loss = F.binary_cross_entropy_with_logits(margin, yes.float(), weight=class_weights[yes.long()])
                rank_loss = logits.new_zeros(())
                if yes.any():
                    scores = rankings[yes].log_softmax(dim=-1)
                    rank_loss = -scores.masked_fill(~good[yes], float("-inf")).logsumexp(dim=-1).mean()
                loss = gate_loss + rank_loss
                if not loss.isfinite():
                    raise RuntimeError("Nonfinite edit-selector loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
                optimizer.step()
                losses.append(loss.item())
            dev_scores = readout(scorer, features[dev], dev_cases)
            row = {"lr": rate, "epoch": epoch, "loss": mean(losses)}
            for cutoff in CUTOFFS:
                val = evaluate(dev_cases, choose(dev_scores, cutoff))
                unsuccessful_without_damage = val["edited"] - val["strict"] - val["harmed"]
                score = (2 * val["strict"] - val["harmed"] - 0.25 * unsuccessful_without_damage,
                         val["strict"], -val["lost"], -val["false_skips"], -abs(cutoff))
                if best_score is None or score > best_score:
                    best_score = score
                    winner = {**row, "cutoff": cutoff, "validation": val}
                    weights = {k: v.detach().cpu().clone() for k, v in scorer.state_dict().items()}
            history.append({**row, "zero_cutoff": evaluate(dev_cases, choose(dev_scores, 0.0))})
    assert weights is not None and winner is not None
    log_event(run_dir, "gatefree_checkpoint_selected", mode=mode, **winner)
    return weights, {"winner": winner, "history": history, "training_edit_labels": int(eligible[train].sum()),
                     "training_skip_labels": int((~eligible[train]).sum()),
                     "parameters_trained": sum(p.numel() for p in scorer.parameters())}


def read_ledger(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def train_one(previous, run_dir, mode, model_root=MODEL_DIR):
    previous, run_dir, model_root = Path(previous), Path(run_dir), Path(model_root)
    development = read_ledger(previous)
    render = cf_inputs if mode == "measured" else projected_inputs
    scorer, features, _, encoder = native_features(development, model_root, run_dir, render=render)
    weights, info = fit(scorer, features, development, run_dir, mode)
    model_dir = model_root / "DWSP-d1-omni-600M-scorer" / run_dir.name
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = model_dir / f"{mode}_scorer.safetensors"
    save_file(weights, checkpoint, metadata={"base": NATIVE["repo"], "revision": NATIVE["revision"],
                                              "part": "head.scorer", "mode": mode})
    save_json(model_dir / f"{mode}_training.json", {**info, "encoder": encoder, "checkpoint": str(checkpoint)})


def lock(run_dir, model_root=MODEL_DIR):
    run_dir = Path(run_dir)
    model_dir = Path(model_root) / "DWSP-d1-omni-600M-scorer" / run_dir.name
    training = {mode: json.loads((model_dir / f"{mode}_training.json").read_text()) for mode in MODES}
    save_json(model_dir / "training_metadata.json", training)
    save_json(run_dir / "locked_checkpoints.json", {
        mode: {"checkpoint": training[mode]["checkpoint"],
               "sha256": sha256(Path(training[mode]["checkpoint"]).read_bytes()).hexdigest(),
               "cutoff": training[mode]["winner"]["cutoff"]} for mode in MODES
    })
    return training


def prospective_cases(previous, run_dir):
    development = read_ledger(previous)
    test_path = run_dir / "fresh_counterfact.jsonl"
    fresh = read_ledger(test_path)
    if len(fresh) != 24 or len({subject_key(c["subject"]) for c in [*development, *fresh]}) != len(development) + len(fresh):
        raise ValueError("Unexpected size or subject overlap in prospective holdout")
    return test_path, fresh


def test_one(previous, run_dir, mode, model_root=MODEL_DIR):
    previous, run_dir, model_root = Path(previous), Path(run_dir), Path(model_root)
    locked = json.loads((run_dir / "locked_checkpoints.json").read_text())[mode]
    if sha256(Path(locked["checkpoint"]).read_bytes()).hexdigest() != locked["sha256"]:
        raise ValueError("Controller checkpoint changed after validation")
    _, fresh = prospective_cases(previous, run_dir)
    render = cf_inputs if mode == "measured" else projected_inputs
    scorer, features, native, encoder = native_features(fresh, model_root, run_dir, render=render)
    picks = {}
    if mode == "measured":
        picks["current_native"] = native.mean(dim=1).argmax(-1).tolist()
        old_checkpoint = model_root / "DWSP-d1-omni-600M-scorer" / previous.parent.name / "native_scorer.safetensors"
        scorer.load_state_dict(load_file(str(old_checkpoint)))
        old = predict(scorer, features)
        picks["previous_raw"] = old.argmax(dim=-1).tolist()
        picks["previous_with_check"] = [choose_with_preview(c, p.tolist()) for c, p in zip(fresh, old, strict=True)]
    scorer.load_state_dict(load_file(locked["checkpoint"]))
    values = readout(scorer, features, fresh)
    cutoff = locked["cutoff"]
    picks[mode] = choose(values, cutoff)
    trace = [{"edit_vs_skip_logit": float(margin), "cutoff": cutoff, "choice": pick,
              "conditional_edit_scores": edit_scores.tolist()}
             for margin, edit_scores, pick in zip(values[0], values[1], picks[mode], strict=True)]
    save_json(run_dir / f"{mode}_predictions.json", {"picks": picks, "trace": trace, "encoder": encoder})


def combine(previous, run_dir, model_root=MODEL_DIR):
    run_dir = Path(run_dir)
    model_dir = Path(model_root) / "DWSP-d1-omni-600M-scorer" / run_dir.name
    training = json.loads((model_dir / "training_metadata.json").read_text())
    test_path, fresh = prospective_cases(previous, run_dir)
    picks = {"original": [next(i for i, o in enumerate(c["candidates"]) if o["action"] == "none")
                          for c in fresh],
             "measured_rule": [measured_rule(c) for c in fresh]}
    output = {mode: json.loads((run_dir / f"{mode}_predictions.json").read_text()) for mode in MODES}
    for mode, predictions in output.items():
        picks.update(predictions["picks"])
        training[mode]["test_encoder"] = predictions["encoder"]
    trace = [{mode: output[mode]["trace"][i] for mode in MODES} for i in range(len(fresh))]
    summaries = {}
    for name, choice in picks.items():
        stats = summarize_test(fresh, choice)
        summaries[name] = {**stats, **evaluate(fresh, choice)}
    with (run_dir / "direct_decisions.jsonl").open("w") as stream:
        for case, decisions in zip(fresh, trace, strict=True):
            stream.write(json.dumps({"case_id": case["case_id"], "subject": case["subject"], **decisions,
                                     "candidate_ids": [{k: o[k] for k in ("action", "layer", "position", "strength") if k in o}
                                                       for o in case["candidates"]]}, allow_nan=False) + "\n")
    result = {"models": summaries, "training": training, "ledger_hash": sha256(test_path.read_bytes()).hexdigest(),
              "strict_candidate_available": sum(any(o["metrics"]["strict_new_fact"] for o in c["candidates"]) for c in fresh),
              "paired_strict": {name: paired_strict_difference(summaries[name], summaries["previous_with_check"])
                                for name in MODES}}
    save_json(run_dir / "direct_results.json", result)
    return result


if __name__ == "__main__":
    import sys

    stage, previous, run_dir, *modes = sys.argv[1:]
    if stage == "lock":
        lock(run_dir)
    else:
        steps = {"train": train_one, "test": test_one, "combine": combine}
        steps[stage](previous, run_dir, *modes)
