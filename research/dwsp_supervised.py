"""Supervise d1-Omni's existing option scorer on measured Qwen edits."""

from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from transformers import AutoModel

from dwsp_models import MODEL_DIR, PROJECT_DIR, cuda_details
from dwsp_omni import CONTROLLER, start_omni
from dwsp_pilot import log_event, save_json

NATIVE = {
    "repo": "LiquidAI/d1-omni-600M",
    "revision": "414f8d6438174f5b2133a9c21a478fc42625e308",
    "directory": "LiquidAI-d1-omni-600M",
}
PROMPT = (
    "Pick the action most likely to undo an accidental weight amplification while preserving other behavior. "
    "An unusual row is evidence of a fault. The margin change was measured on development prompts. "
    "Choose leave unchanged when the evidence for a repair is weak."
)
ROTATIONS = (0, 2, 4, 6)
TEMPERATURE = 1.1751071214675903


def inputs_for(case, rotation):
    candidates = case["candidates"]
    labels = [chr(ord("A") + index) for index in range(len(candidates))]
    lines, labels_text = [], {}
    for label, candidate in zip(labels, candidates, strict=True):
        if candidate["action"] == "none":
            lines.append(f"{label}: leave Qwen unchanged, development margin change +0.000.")
            labels_text[label] = "Leave unchanged"
        else:
            effect = candidate["outcome"]["observed"]["mean_candidate_margin_delta"]
            ratio = candidate["weight_to_peer"]
            size = "extreme outlier" if ratio >= 10 else "ordinary range"
            effect_word = "strong improvement" if effect >= 0.2 else "small improvement" if effect > 0 else "no improvement"
            lines.append(
                f"{label}: {size}, size {ratio:.2f}x peer, activation RMS {candidate['activation']['rms']:.3f}, "
                f"divide by {candidate['divisor']}, projected size {candidate['projected_to_peer']:.2f}x peer, "
                f"{effect_word} ({effect:+.3f})."
            )
            labels_text[label] = f"Edit {label}"
    state = "Results of temporary repairs in Qwen. A positive margin favors the expected answers.\n" + "\n".join(lines)
    order = labels[rotation:] + labels[:rotation]
    question = {"type":"choice","instructions":PROMPT,"criteria":{key:labels_text[key] for key in order}}
    indices = [ord(key)-ord("A") for key in order]
    return state, question, indices


def read_cases(path):
    cases = [json.loads(line) for line in Path(path).open()]
    if not cases or len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("The activation dataset is empty or contains duplicate cases.")
    split = {key:[case for case in cases if case["split"]==key] for key in ("train","validation","test")}
    if any(not rows for rows in split.values()):
        raise ValueError("Require independent train, validation, and test cases.")
    seen = {case["fault"]["layer"] for key in ("train","validation") for case in split[key] if case["fault"]}
    heldout = {case["fault"]["layer"] for case in split["test"] if case["fault"]}
    if seen & heldout:
        raise ValueError(f"Fresh fault layers overlap with training: {seen & heldout}")
    return cases,split


def native_features(cases, model_root, run_dir, *, render=inputs_for):
    """Capture the native scorer input and preserve its exact option order."""
    free = cuda_details()["free_mib"]
    if free < 3400:
        raise RuntimeError(f"Unload Qwen before native d1 feature extraction. CUDA free: {free} MiB")
    base_path = Path(model_root)/NATIVE["directory"]
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    model = AutoModel.from_pretrained(base_path, trust_remote_code=True, local_files_only=True,
                                      use_safetensors=True, dtype=torch.float32, device_map={"":"cuda:0"})
    model.eval().requires_grad_(False)
    captured = []
    def capture(_module, inputs):
        captured.append(inputs[0].detach().cpu())
    handle = model.head.scorer.register_forward_pre_hook(capture)
    features, base, sequence = [],[],[]
    for case in cases:
        for rotation in ROTATIONS:
            state, question, indices = render(case,rotation)
            sequence.append((case,state,question,indices))
    try:
        for offset in range(0,len(sequence),2):
            group = sequence[offset:offset+2]
            captured.clear()
            native = model.system_one_batch([(state, {"edit":question}) for _,state,question,_ in group])
            if len(captured) != 1 or captured[0].shape[0] != len(group):
                raise RuntimeError("The native System One scorer did not expose one feature row per request.")
            for batch_index, (case,_,_,indices) in enumerate(group):
                probabilities = list(native[batch_index]["answers"]["edit"]["probabilities"].values())
                inverse = sorted(range(len(indices)), key=indices.__getitem__)
                values = captured[0][batch_index]
                if values.shape[0] != len(indices):
                    raise RuntimeError("Mismatch between scorer activations and the candidate choices.")
                features.append(values[inverse])
                base.append(torch.tensor(probabilities)[inverse])
            if offset % 24 == 0:
                log_event(run_dir,"native_inputs_encoded",count=offset+len(group),total=len(sequence))
    finally:
        handle.remove()
    nopt = features[0].shape[0]
    temp_key = "choice:6-10" if 6 <= nopt <= 10 else None
    if temp_key is None or abs(model.config.temperatures[temp_key]-TEMPERATURE) > 1e-6:
        raise ValueError("Unexpected native scoring temperature for this number of options.")
    scorer = deepcopy(model.head.scorer)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    features = torch.stack(features).view(len(cases),len(ROTATIONS),nopt,-1)
    base = torch.stack(base).view(len(cases),len(ROTATIONS),nopt)
    with torch.no_grad():
        reconstructed = torch.cat([torch.softmax(scorer(batch.cuda()).squeeze(-1)/TEMPERATURE,dim=-1).cpu()
                                   for batch in features.split(8)])
        parity = (reconstructed - base).abs().max().item()
    if parity > 4e-5:
        raise RuntimeError(f"Native scorer did not reproduce original probabilities: {parity:.6g}")
    metadata={"encoder_peak_cuda_mib":round(torch.cuda.max_memory_allocated()/2**20),
              "feature_tensor_shape":list(features.shape),"native_max_parity_error":parity,
              "feature_extraction_seconds":round(perf_counter()-started,2)}
    return scorer,features,base,metadata


@torch.no_grad()
def predict(scorer, features):
    scorer.eval()
    outputs = [torch.softmax(scorer(batch.cuda()).squeeze(-1)/TEMPERATURE,dim=-1).mean(dim=1).cpu()
               for batch in features.split(8)]
    return torch.cat(outputs)


def fit_native_scorer(scorer,features,cases,run_dir,max_epochs=30):
    """Fit the existing scorer weights with a listwise cross-entropy loss."""
    labels = torch.tensor([case["label"] for case in cases],dtype=torch.long)
    train = [i for i,case in enumerate(cases) if case["split"]=="train"]
    validation = [i for i,case in enumerate(cases) if case["split"]=="validation"]
    scorer.requires_grad_(True)
    torch.manual_seed(715)
    torch.cuda.reset_peak_memory_stats()
    optimizer=torch.optim.AdamW(scorer.parameters(),lr=6e-5,weight_decay=0.01)
    rng=random.Random(715)
    criterion=nn.CrossEntropyLoss()
    initial = predict(scorer,features[validation])
    initial_loss = -initial[range(len(validation)),labels[validation]].clamp_min(1e-9).log().mean().item()
    initial_accuracy = (initial.argmax(-1)==labels[validation]).float().mean().item()
    best_loss,best_epoch,best = float("inf"),0,None
    history=[]
    for epoch in range(1,max_epochs+1):
        scorer.train()
        rng.shuffle(train)
        losses=[]
        for start in range(0,len(train),8):
            ix=train[start:start+8]
            batch=features[ix].cuda()
            target=labels[ix].cuda().repeat_interleave(len(ROTATIONS))
            optimizer.zero_grad(set_to_none=True)
            logits=scorer(batch).squeeze(-1).flatten(0,1) / TEMPERATURE
            loss=criterion(logits,target)
            if not bool(loss.isfinite()):
                raise RuntimeError("Supervised scorer loss became non-finite.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(),1.0)
            optimizer.step()
            losses.append(loss.item())
        validation_probs=predict(scorer,features[validation])
        validation_loss=-validation_probs[range(len(validation)),labels[validation]].clamp_min(1e-9).log().mean().item()
        accuracy=(validation_probs.argmax(-1)==labels[validation]).float().mean().item()
        row={"epoch":epoch,"train_loss":mean(losses),"validation_loss":validation_loss,"validation_accuracy":accuracy}
        history.append(row)
        if validation_loss < best_loss:
            best_loss,best_epoch=validation_loss,epoch
            best={key:value.detach().cpu().clone() for key,value in scorer.state_dict().items()}
        if epoch in (1,5,10,20,30):
            log_event(run_dir,"supervised_epoch",**row)
    scorer.load_state_dict(best)
    train_info={"method":"native scorer only, frozen d1 encoder and decision contextualization layers",
                "trainable_parameters":sum(param.numel() for param in scorer.parameters()),
                "initial_validation_loss":initial_loss,"initial_validation_accuracy":initial_accuracy,
                "best_epoch":best_epoch,"history":history,
                "training_peak_cuda_mib":round(torch.cuda.max_memory_allocated()/2**20),
                "optimizer":"AdamW","learning_rate":6e-5,"seed":715}
    return scorer,train_info


def gguf_predictions(cases,run_dir,model_root, *, render=inputs_for):
    path=Path(model_root)/CONTROLLER["directory"]/CONTROLLER["filename"]
    predictions={}
    with start_omni(path,cuda_details()["name"],PROJECT_DIR/".cache") as (choose,runtime):
        for case in cases:
            runs=[]
            for rotation in ROTATIONS:
                state,question,indices=render(case,rotation)
                response=choose(state,{"edit":question})
                probs=response["answers"]["edit"]["probabilities"]
                runs.append([probs[chr(ord("A")+index)] for index in range(len(indices))])
            predictions[case["case_id"]]=[mean(row) for row in zip(*runs,strict=True)]
            log_event(run_dir,"gguf_test_case",case=case["case_id"],probabilities=predictions[case["case_id"]])
    return predictions,runtime


def compare_test(test_cases, predictions):
    report={}
    for system,picks in predictions.items():
        rows=[]
        for case in test_cases:
            probabilities=picks[case["case_id"]]
            choice=max(range(len(probabilities)),key=lambda i:probabilities[i])
            action=case["candidates"][choice]
            fault=case["fault"]
            hit=(action["action"]=="scale" and
                 (action["layer"],action["row"])==(fault["layer"],fault["row"])) if fault else None
            inverse=(hit and action["divisor"]==fault["factor"]) if fault else None
            rows.append({"case_id":case["case_id"],"fault":fault,"label":case["label"],"choice":choice,
                         "probabilities":probabilities,
                         "action":{k:action[k] for k in ("action","layer","row","divisor") if k in action},
                         "exact_row":hit,"exact_inverse":inverse,"observed_gain":action["outcome"]["observed"]["mean_candidate_margin_delta"],
                         "transfer":action["outcome"]["transfer"],
                         "transfer_correct_before":sum(r["correct"] for r in case["damaged"]["transfer"])})
        faults=[row for row in rows if row["fault"] is not None]
        clean=[row for row in rows if row["fault"] is None]
        report[system]={"label_correct":sum(row["label"]==row["choice"] for row in rows),
                        "cases":len(rows),"exact_row":sum(row["exact_row"] for row in faults),
                        "exact_inverse":sum(row["exact_inverse"] for row in faults),"fault_cases":len(faults),
                        "clean_no_edit":sum(row["action"]["action"]=="none" for row in clean),"clean_cases":len(clean),
                        "transfer_margin_recovery":mean(row["transfer"]["margin_error_recovered"] for row in faults
                                                        if row["transfer"]["margin_error_recovered"] is not None),
                        "transfer_accuracy":mean(row["transfer"]["two_choice_accuracy"] for row in rows),
                        "case_results":rows}
    return report


def train_and_compare(dataset,model_root=MODEL_DIR):
    dataset=Path(dataset)
    run_dir=dataset.parent
    cases, split=read_cases(dataset)
    scorer,features,base,encoder_info=native_features(cases,model_root,run_dir)
    log_event(run_dir,"native_features_ready",**encoder_info)
    scorer,training=fit_native_scorer(scorer,features,cases,run_dir)
    test_indices=[index for index,case in enumerate(cases) if case["split"]=="test"]
    tuned=predict(scorer,features[test_indices])
    model_dir=Path(model_root)/"DWSP-d1-omni-600M-scorer"/run_dir.name
    model_dir.mkdir(parents=True,exist_ok=True)
    weights=model_dir/"native_scorer.safetensors"
    save_file({key:value.detach().cpu().contiguous() for key,value in scorer.state_dict().items()},str(weights),
              metadata={"base":NATIVE["repo"],"revision":NATIVE["revision"],"part":"head.scorer"})
    scorer.load_state_dict(load_file(str(weights)))
    if not torch.equal(tuned,predict(scorer,features[test_indices])):
        raise RuntimeError("Saved scorer did not reproduce the selected checkpoint scores.")
    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    gguf,runtime=gguf_predictions(split["test"],run_dir,model_root)
    predictions={"current_q8":gguf,
                 "untrained_native":{case["case_id"]:base[index].mean(dim=0).tolist()
                                     for case,index in zip(split["test"],test_indices,strict=True)},
                 "supervised_native_scorer":{case["case_id"]:scores.tolist()
                                             for case,scores in zip(split["test"],tuned,strict=True)}}
    rule={}
    for case in split["test"]:
        winner=max(range(len(case["candidates"])),key=lambda i:(
            case["candidates"][i]["outcome"]["observed"]["mean_candidate_margin_delta"],
            case["candidates"][i]["action"]=="none",
        ))
        rule[case["case_id"]]=[float(i==winner) for i in range(len(case["candidates"]))]
    predictions["max_observed_gain"]=rule
    report=compare_test(split["test"],predictions)
    save_json(model_dir/"training_metadata.json",{"base":NATIVE,"dataset":str(dataset),"training":training,
              "decision_prompt":PROMPT,"rotations":ROTATIONS,"temperature":TEMPERATURE})
    output={"utc":datetime.now(timezone.utc).isoformat(),"weights":str(weights),"native":NATIVE,
            "gguf_runtime":runtime,"cases_by_split":{key:len(rows) for key,rows in split.items()},
            "encoder":encoder_info,"training":training,"test":report}
    save_json(run_dir/"supervised_results.json",output)
    return output
