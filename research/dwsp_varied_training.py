"""Train the native d1 option scorer on repair and no-edit supervision."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from dwsp_models import MODEL_DIR
from dwsp_pilot import log_event, save_json
from dwsp_supervised import NATIVE, ROTATIONS, TEMPERATURE, gguf_predictions, native_features, predict, read_cases

PROMPT = (
    "Choose a weight correction only when it is likely to improve answers and preserve other behavior. "
    "The data describe measured effects on development prompts. Small gains can occur even on an intact model. "
    "Leave the weights alone if none of the tested edits has convincing evidence of benefit."
)
LABELS = ("repair", "clean", "no_help")
OPTIMIZERS = (0.0002, 0.0006)
EPOCHS = 24


def varied_inputs(case, rotation):
    options = case["candidates"]
    names = [chr(ord("A") + i) for i in range(len(options))]
    before = case["damaged"]["observed"]
    descriptions, criteria = [], {}
    for name, option in zip(names, options, strict=True):
        if option["action"] == "none":
            criteria[name] = "Leave the weights unchanged"
            descriptions.append(f"{name}: keep the current weights and measured answers.")
            continue
        after = option["scores"]["observed"]
        shifts = [a["margin"] - b["margin"] for b, a in zip(before, after, strict=True)]
        gain = mean(shifts)
        changed = sum((a["correct"] != b["correct"]) for a, b in zip(before, after, strict=True))
        harms = sum(change < -0.05 for change in shifts)
        improvement = "large gain" if gain >= 0.2 else "small gain" if gain > 0.03 else "flat or worse"
        shape = "very large row" if option["weight_to_peer"] >= 8 else "ordinary-sized row"
        criteria[name] = f"Apply tested edit {name}"
        descriptions.append(
            f"{name}: {shape} ({option['weight_to_peer']:.1f}x peers), activation RMS {option['activation']['rms']:.2f}, "
            f"divide by {option['divisor']}, result {option['projected_to_peer']:.2f}x peers. "
            f"{improvement} ({gain:+.3f}); {harms} of {len(shifts)} margins worsened. "
            f"Correct answers {sum(a['correct'] for a in after)}/{len(after)}; {changed} preferences changed."
        )
    ordered = names[rotation:] + names[:rotation]
    state = (
        f"Qwen currently prefers the expected answer on {sum(p['correct'] for p in before)} of {len(before)} development prompts. "
        "Positive score changes favor the expected words.\n" + "\n".join(descriptions)
    )
    question = {"type":"choice","instructions":PROMPT,"criteria":{name:criteria[name] for name in ordered}}
    return state, question, [ord(name) - ord("A") for name in ordered]


def correct_action(case, choice):
    candidate = case["candidates"][choice]
    if case["label_kind"] == "repair":
        return candidate.get("meets_repair_policy", False)
    return candidate["action"] == "none"


def validation_metrics(scorer, features, cases):
    probs = predict(scorer, features)
    picks = probs.argmax(-1).tolist()
    labels = [case["label"] for case in cases]
    accuracy = {}
    for kind in LABELS:
        wins = [correct_action(case, pick) for case, pick in zip(cases, picks, strict=True) if case["label_kind"] == kind]
        if wins:
            accuracy[kind] = mean(wins)
    return {"macro_action_accuracy":mean(accuracy.values()), "by_kind":accuracy,
            "exact_label_accuracy":mean(label == pick for label, pick in zip(labels,picks,strict=True)),
            "validation_loss":-probs[range(len(labels)),labels].clamp_min(1e-9).log().mean().item()}


def fit_varied(scorer, features, cases, run_dir):
    initial_weights = {key:value.detach().cpu().clone() for key,value in scorer.state_dict().items()}
    fit_indices = [i for i,c in enumerate(cases) if c["split"]=="train"]
    dev_indices = [i for i,c in enumerate(cases) if c["split"]=="validation"]
    dev_cases = [cases[i] for i in dev_indices]
    kinds = {case["label_kind"] for case in dev_cases}
    if kinds != set(LABELS):
        raise ValueError(f"Expected all three validation classes, found {sorted(kinds)}.")
    for kind in LABELS:
        if not any(cases[i]["label_kind"] == kind for i in fit_indices):
            raise ValueError(f"Missing training examples of {kind}.")

    target = torch.tensor([case["label"] for case in cases], dtype=torch.long)
    stops = torch.tensor([next(i for i,c in enumerate(case["candidates"]) if c["action"] == "none") for case in cases])
    balance = {kind:len(fit_indices) / (len(LABELS) * sum(cases[i]["label_kind"] == kind for i in fit_indices))
               for kind in LABELS}
    weights = torch.tensor([balance[case["label_kind"]] for case in cases])
    initial = validation_metrics(scorer, features[dev_indices], dev_cases)
    scorer.requires_grad_(True)
    torch.cuda.reset_peak_memory_stats()
    winner = None
    best_key = (-1.0, -1.0, float("-inf"))
    sweeps = []
    for lr in OPTIMIZERS:
        scorer.load_state_dict(initial_weights)
        fit_indices.sort()
        rng = random.Random(1117)
        optimizer = torch.optim.AdamW(scorer.parameters(),lr=lr,weight_decay=0.01)
        history = []
        for epoch in range(1,EPOCHS+1):
            rng.shuffle(fit_indices)
            scorer.train()
            losses = []
            for offset in range(0,len(fit_indices),8):
                indices = fit_indices[offset:offset+8]
                batch = features[indices].cuda()
                labels = target[indices].cuda().repeat_interleave(len(ROTATIONS))
                no_edit = stops[indices].cuda().repeat_interleave(len(ROTATIONS))
                weight = weights[indices].cuda().repeat_interleave(len(ROTATIONS))
                optimizer.zero_grad(set_to_none=True)
                logits = scorer(batch).squeeze(-1).flatten(0,1) / TEMPERATURE
                rows = torch.arange(len(labels),device="cuda")
                no_edit_score = logits[rows,no_edit]
                mask = F.one_hot(no_edit,num_classes=logits.shape[-1]).bool()
                best_edit_score = logits.masked_fill(mask,float("-inf")).amax(dim=-1)
                switch_loss = F.binary_cross_entropy_with_logits(
                    no_edit_score - best_edit_score,(labels==no_edit).float(),reduction="none"
                )
                list_loss = F.cross_entropy(logits,labels,reduction="none")
                loss = ((list_loss + 0.6 * switch_loss) * weight).sum() / weight.sum()
                if not bool(loss.isfinite()):
                    raise RuntimeError("Nonfinite supervised loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(scorer.parameters(),1.0)
                optimizer.step()
                losses.append(loss.item())
            val = validation_metrics(scorer,features[dev_indices],dev_cases)
            row = {"epoch":epoch,"train_loss":mean(losses),**val}
            history.append(row)
            key=(val["macro_action_accuracy"],val["exact_label_accuracy"],-val["validation_loss"])
            if key > best_key:
                best_key = key
                best = {k:v.detach().cpu().clone() for k,v in scorer.state_dict().items()}
                winner = {"learning_rate":lr,"epoch":epoch,"validation":val}
            if epoch in (1,8,16,EPOCHS):
                log_event(run_dir,"varied_training_epoch",learning_rate=lr,**row)
        sweeps.append({"learning_rate":lr,"epochs":history})
    scorer.load_state_dict(best)
    return scorer, {"trainable_parameters":sum(p.numel() for p in scorer.parameters()), "initial_validation":initial,
                    "winner":winner,"sweeps":sweeps,"class_weights":balance,
                    "training_peak_cuda_mib":round(torch.cuda.max_memory_allocated()/2**20),
                    "selection":"validation macro action accuracy, exact label accuracy, then cross-entropy"}


def summarize_predictions(cases, probabilities):
    rows=[]
    for case in cases:
        scores=probabilities[case["case_id"]]
        choice=max(range(len(scores)),key=scores.__getitem__)
        candidate=case["candidates"][choice]
        fault=case["fault"]
        is_fault_row=bool(fault and fault["tensor"]=="down_proj" and candidate["action"]=="scale"
                          and (candidate["layer"],candidate["row"])==(fault["layer"],fault["row"]))
        is_exact=is_fault_row and candidate["divisor"]==fault["factor"]
        kind=case["label_kind"]
        outcome=candidate["outcome"]["transfer"]
        baseline=next(c["outcome"]["transfer"] for c in case["candidates"] if c["action"]=="none")
        added_drift=outcome["mean_absolute_margin_shift_from_clean"]-baseline["mean_absolute_margin_shift_from_clean"]
        rows.append({"case_id":case["case_id"],"family":case["family"],"fault":fault,"label_kind":kind,"label":case["label"],
                     "chosen_index":choice,"probabilities":scores,
                     "action":{k:candidate[k] for k in ("action","layer","row","divisor") if k in candidate},
                     "policy_correct":correct_action(case,choice),"exact_row":is_fault_row,"exact_inverse":is_exact,
                     "transfer_added_margin_error":added_drift,"transfer":outcome})
    by_kind={}
    for kind in LABELS:
        group=[row for row in rows if row["label_kind"]==kind]
        by_kind[kind]={"n":len(group),"policy_correct":sum(row["policy_correct"] for row in group),
                       "no_edit":sum(row["action"]["action"]=="none" for row in group)}
    repairs=[row for row in rows if row["label_kind"]=="repair"]
    no_ops=[row for row in rows if row["label_kind"]!="repair"]
    recovery=[row["transfer"]["margin_error_recovered"] for row in repairs
              if row["transfer"]["margin_error_recovered"] is not None]
    return {"total":len(rows),"policy_correct":sum(row["policy_correct"] for row in rows),
            "exact_label":sum(row["label"]==row["chosen_index"] for row in rows),
            "by_kind":by_kind,"exact_repairable_row":sum(row["exact_row"] for row in repairs),
            "exact_repairable_inverse":sum(row["exact_inverse"] for row in repairs),
            "mean_repair_transfer_recovery":mean(recovery) if recovery else None,
            "mean_unnecessary_edit_transfer_drift":mean(row["transfer_added_margin_error"] for row in no_ops) if no_ops else None,
            "case_results":rows}


def train_varied(dataset,model_root=MODEL_DIR,prior_weights=None):
    dataset=Path(dataset)
    run_dir=dataset.parent
    collection=read_collection(run_dir)
    cases,splits=read_cases(dataset)
    if len(cases) != sum(sum(counts.values()) for counts in collection["planned_cases"].values()):
        raise ValueError("Incomplete varied collection")
    seen_prompts = {}
    for split,partition in splits.items():
        seen_prompts[split] = {row["prefix"] for case in partition for group in case["damaged"].values() for row in group}
    if (seen_prompts["test"] & (seen_prompts["train"] | seen_prompts["validation"])):
        raise ValueError("The fresh test prompts overlap with training or validation.")
    if {c["label_kind"] for c in splits["test"]} != set(LABELS):
        raise ValueError("Fresh evaluation needs repairs, intact controls, and damaged no-edit cases.")
    scorer,features,base,encoder_info=native_features(cases,model_root,run_dir,render=varied_inputs)
    log_event(run_dir,"varied_native_features_ready",**encoder_info)
    test_indices=[i for i,c in enumerate(cases) if c["split"]=="test"]
    if prior_weights is not None:
        old_scorer=deepcopy(scorer)
        old_scorer.load_state_dict(load_file(str(prior_weights)))
        prior=predict(old_scorer,features[test_indices])
        del old_scorer
    scorer,training=fit_varied(scorer,features,cases,run_dir)
    test=splits["test"]
    tuned=predict(scorer,features[test_indices])
    model_dir=Path(model_root)/"DWSP-d1-omni-600M-scorer"/run_dir.name
    model_dir.mkdir(parents=True,exist_ok=True)
    weights=model_dir/"native_scorer.safetensors"
    save_file({key:value.detach().cpu().contiguous() for key,value in scorer.state_dict().items()},str(weights),
              metadata={"base":NATIVE["repo"],"revision":NATIVE["revision"],"part":"head.scorer","dataset":"varied-v2"})
    scorer.load_state_dict(load_file(str(weights)))
    if not torch.equal(tuned,predict(scorer,features[test_indices])):
        raise RuntimeError("Saved weights changed the reported predictions")
    del scorer
    torch.cuda.empty_cache()

    gguf,runtime=gguf_predictions(test,run_dir,model_root,render=varied_inputs)
    def remap(tensor):
        return {case["case_id"]:row.tolist() for case,row in zip(test,tensor,strict=True)}
    result={"current_q8":gguf,"untrained_native":remap(base[test_indices].mean(dim=1)),"varied_scorer":remap(tuned)}
    if prior_weights is not None:
        result["previous_scorer"]=remap(prior)
    rule={}
    for case in test:
        options=case["candidates"]
        best=max(range(len(options)),key=lambda i:(options[i]["outcome"]["observed"]["mean_candidate_margin_delta"],
                                                  options[i]["action"]=="none"))
        rule[case["case_id"]]=[float(i==best) for i in range(len(options))]
    result["measured_gain_rule"]=rule
    evaluation={key:summarize_predictions(test,p) for key,p in result.items()}
    metadata={"base":NATIVE,"dataset_sha256":sha256(dataset.read_bytes()).hexdigest(),
              "dataset":str(dataset),"training":training,"native_encoder":encoder_info,
              "prompt":PROMPT,"rotations":ROTATIONS,"temperature":TEMPERATURE}
    save_json(model_dir/"training_metadata.json",metadata)
    output={"weights":str(weights), "prior_weights":str(prior_weights) if prior_weights else None,
            "collection":collection,"training":training,"native_encoder":encoder_info,
            "gguf_runtime":runtime,"test":evaluation,"dataset_sha256":metadata["dataset_sha256"]}
    save_json(run_dir/"varied_supervised_results.json",output)
    log_event(run_dir,"varied_training_completed",weights=str(weights))
    return output


def read_collection(run_dir):
    return json.loads((run_dir / "qwen_collection.json").read_text())
