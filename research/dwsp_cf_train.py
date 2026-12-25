"""Train native d1-Omni to select benchmark edits from observable probes."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from dwsp_cf_experiment import SPLIT_SIZE, subject_key
from dwsp_models import MODEL_DIR
from dwsp_pilot import log_event, save_json
from dwsp_supervised import NATIVE, ROTATIONS, TEMPERATURE, gguf_predictions, native_features, predict

PROMPT = ("Choose the weight edit that makes the requested answer win on both tested wordings while preserving "
          "the nearby facts that Qwen answered correctly. If no tested edit meets those conditions, choose no edit.")
RATES=(0.0002,0.0006)
EPOCHS=26


def cf_inputs(case,rotation):
    labels=[chr(ord("A")+i) for i in range(len(case["candidates"]))]
    options={}
    rows=[]
    for label,candidate in zip(labels,case["candidates"],strict=True):
        if candidate["action"]=="none":
            options[label]="No edit. Keep the original weights."
            rows.append(f"{label}: no weight change.")
        else:
            m=candidate["metrics"]
            wins=int(m["rewrite_margin"]>0)+int(m["preview_margin"]>0)
            lost=m["preview_neighbors_lost"]
            word="no nearby answers lost" if not lost else f"{lost} nearby answers lost"
            options[label]=f"{wins} of 2 new answers win. {word}."
            rows.append(f"{label}: rewrite margin {m['rewrite_margin']:+.2f}, second wording {m['preview_margin']:+.2f}; "
                        f"{word}; matrix changed by {100*candidate['weight_change']['relative_l2']:.2f} percent.")
    ordered=labels[rotation:]+labels[:rotation]
    state=(f"The requested change gives {case['subject']} the answer {case['new']} in place of {case['old']}. "
           "A positive margin favors the new answer. Results on the probes available before final scoring:\n"+
           "\n".join(rows))
    return state,{"type":"choice","instructions":PROMPT,"criteria":{key:options[key] for key in ordered}},[
        ord(key)-ord("A") for key in ordered
    ]


def passes_preview(candidate):
    return (candidate["action"]=="edit" and candidate["metrics"]["rewrite_margin"]>0
            and candidate["metrics"]["preview_margin"]>0 and candidate["metrics"]["preview_neighbors_lost"]==0)


def choose_with_preview(case,probs):
    legal=[i for i,c in enumerate(case["candidates"]) if passes_preview(c)]
    if legal:
        return max(legal,key=probs.__getitem__)
    return next(i for i,c in enumerate(case["candidates"]) if c["action"]=="none")


def measured_rule(case):
    options=case["candidates"]
    legal=[i for i,c in enumerate(options) if passes_preview(c)]
    if not legal:
        return next(i for i,c in enumerate(options) if c["action"]=="none")
    return max(legal,key=lambda i:(
        min(options[i]["metrics"]["rewrite_margin"],options[i]["metrics"]["preview_margin"],4.0),
        -options[i]["weight_change"]["relative_l2"],
    ))


def validation_score(probs,cases):
    raw=probs.argmax(-1).tolist()
    guarded=[choose_with_preview(case,p.tolist()) for case,p in zip(cases,probs,strict=True)]
    observations=[]
    for picks in (raw,guarded):
        metrics=[case["candidates"][i]["metrics"] for case,i in zip(cases,picks,strict=True)]
        observations.append({"joint":sum(m["joint_success"] for m in metrics),
                             "strict":sum(m["strict_new_fact"] for m in metrics),
                             "neighbors_lost":sum(m["blind_neighbors_lost"] for m in metrics)})
    labels=[c["label"] for c in cases]
    return {"raw":observations[0],"guarded":observations[1],
            "cross_entropy":-probs[range(len(labels)),labels].clamp_min(1e-9).log().mean().item(),
            "examples":len(cases)}


def train_scorer(scorer,features,cases,run_dir):
    train=[i for i,c in enumerate(cases) if c["split"]=="train"]
    dev=[i for i,c in enumerate(cases) if c["split"]=="validation"]
    dev_cases=[cases[i] for i in dev]
    labels=torch.tensor([c["label"] for c in cases],dtype=torch.long)
    acceptable=torch.tensor([[bool(o["metrics"]["joint_success"] if c["candidates"][c["label"]]["action"]!="none"
                                  else o["action"]=="none") for o in c["candidates"]] for c in cases])
    none_choice=torch.tensor([next(i for i,o in enumerate(c["candidates"]) if o["action"]=="none") for c in cases])
    initial={k:v.detach().cpu().clone() for k,v in scorer.state_dict().items()}
    initial_score=validation_score(predict(scorer,features[dev]),dev_cases)
    histories=[]
    best=None
    best_key=None
    scorer.requires_grad_(True)
    torch.cuda.reset_peak_memory_stats()
    for rate in RATES:
        scorer.load_state_dict(initial)
        rng=random.Random(8235)
        optimizer=torch.optim.AdamW(scorer.parameters(),lr=rate,weight_decay=0.01)
        history=[]
        training_indices=sorted(train)
        for epoch in range(1,EPOCHS+1):
            scorer.train()
            rng.shuffle(training_indices)
            losses=[]
            for offset in range(0,len(training_indices),8):
                ids=training_indices[offset:offset+8]
                x=features[ids].cuda()
                y=labels[ids].cuda().repeat_interleave(len(ROTATIONS))
                mask=acceptable[ids].cuda().repeat_interleave(len(ROTATIONS),dim=0)
                no=none_choice[ids].cuda().repeat_interleave(len(ROTATIONS))
                optimizer.zero_grad(set_to_none=True)
                z=scorer(x).squeeze(-1).flatten(0,1)/TEMPERATURE
                lp=z.log_softmax(-1)
                valid_loss=-torch.logsumexp(lp.masked_fill(~mask,float("-inf")),dim=-1).mean()
                exact_loss=F.cross_entropy(z,y)
                # Preserve a useful abstain option while learning to rank successful proposals.
                i=torch.arange(len(no),device="cuda")
                decision=z[i,no]-z.masked_fill(F.one_hot(no,z.shape[-1]).bool(),float("-inf")).amax(-1)
                veto_loss=F.binary_cross_entropy_with_logits(decision,(no==y).float())
                loss=valid_loss+0.30*exact_loss+0.25*veto_loss
                if not bool(loss.isfinite()):
                    raise RuntimeError("Nonfinite native scorer training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(scorer.parameters(),1.0)
                optimizer.step()
                losses.append(loss.item())
            val=validation_score(predict(scorer,features[dev]),dev_cases)
            row={"epoch":epoch,"lr":rate,"train_loss":mean(losses),**val}
            history.append(row)
            g=val["guarded"]
            # The raw score breaks ties among checkpoints assessed under the same preview gate.
            key=(g["joint"],g["strict"],-g["neighbors_lost"],val["raw"]["joint"],-val["cross_entropy"])
            if best_key is None or key>best_key:
                best_key=key
                best={k:v.detach().cpu().clone() for k,v in scorer.state_dict().items()}
                winner=row
            if epoch in (1,8,16,EPOCHS):
                log_event(run_dir,"counterfact_training_epoch",**row)
        histories.append({"lr":rate,"epochs":history})
    scorer.load_state_dict(best)
    return scorer,{"parameters":sum(v.numel() for v in scorer.parameters()),"winner":winner,"initial":initial_score,
                   "history":histories,"training_peak_cuda_mib":round(torch.cuda.max_memory_allocated()/2**20),
                   "checkpoint_selection":"guarded validation joint, strict count, locality, raw joint, then loss"}


def summarize_test(cases,choices):
    rows=[]
    for case,index in zip(cases,choices,strict=True):
        o=case["candidates"][index]
        rows.append({"case_id":case["case_id"],"cohort":case["cohort"],"subject":case["subject"],
                     "choice":index,"action":o["action"],"new":case["new"],"old":case["old"],
                     "edit":{k:o[k] for k in ("layer","position","strength","factor_id","weight_change") if k in o},
                     **o["metrics"]})
    return {"n":len(rows),"edited":sum(r["action"]=="edit" for r in rows),
            "rewrite":mean(r["rewrite"] for r in rows),"blind_paraphrase":mean(r["blind_paraphrase"] for r in rows),
            "blind_neighborhood_score":mean(r["blind_neighborhood_score"] for r in rows),
            "blind_neighbors_lost":sum(r["blind_neighbors_lost"] for r in rows),
            "counterfact_plus_score":mean(r["counterfact_plus_score"] for r in rows),
            "mean_counterfact_plus_kl":mean(mean(r["counterfact_plus_kl"]) for r in rows),
            "joint_success":sum(r["joint_success"] for r in rows),"strict_new_fact":sum(r["strict_new_fact"] for r in rows),
            "cohorts":{key:{"n":sum(r["cohort"]==key for r in rows),
                            "joint":sum(r["cohort"]==key and r["joint_success"] for r in rows),
                            "strict":sum(r["cohort"]==key and r["strict_new_fact"] for r in rows)}
                       for key in ("test_a","test_b")}, "cases":rows}



def paired_strict_difference(a,b):
    differences=[int(x["strict_new_fact"])-int(y["strict_new_fact"]) for x,y in zip(a["cases"],b["cases"],strict=True)]
    rng=random.Random(60197)
    draws=sorted(mean(rng.choices(differences,k=len(differences))) for _ in range(5000))
    return {"paired_percentage_point_difference":100*mean(differences),
            "percentile_interval_95":[100*draws[125],100*draws[4874]],
            "gains":sum(v>0 for v in differences),"losses":sum(v<0 for v in differences)}

def train_counterfact(dataset,model_root=MODEL_DIR,prior_weights=None):
    dataset=Path(dataset)
    run_dir=dataset.parent
    cases=[json.loads(line) for line in dataset.open()]
    assert len(cases)==sum(SPLIT_SIZE.values())
    assert len({subject_key(c["subject"]) for c in cases})==len(cases)
    assert {split:sum(c["cohort"]==split for c in cases) for split in SPLIT_SIZE}==SPLIT_SIZE
    scorer,features,base,mem=native_features(cases,model_root,run_dir,render=cf_inputs)
    indices=[i for i,c in enumerate(cases) if c["split"]=="test"]
    testing=[cases[i] for i in indices]
    if prior_weights is not None and prior_weights.is_file():
        prior=deepcopy(scorer)
        prior.load_state_dict(load_file(str(prior_weights)))
        old=predict(prior,features[indices])
        del prior
    else:
        old=None
    scorer,training=train_scorer(scorer,features,cases,run_dir)
    probabilities=predict(scorer,features[indices])
    model_dir=Path(model_root)/"DWSP-d1-omni-600M-scorer"/run_dir.name
    model_dir.mkdir(parents=True,exist_ok=True)
    checkpoint=model_dir/"native_scorer.safetensors"
    save_file({k:v.detach().cpu().contiguous() for k,v in scorer.state_dict().items()},str(checkpoint),
              metadata={"base":NATIVE["repo"],"revision":NATIVE["revision"],"part":"head.scorer"})
    scorer.load_state_dict(load_file(str(checkpoint)))
    if not torch.equal(probabilities,predict(scorer,features[indices])):
        raise RuntimeError("Saved native scorer did not reproduce predictions")
    del scorer
    torch.cuda.empty_cache()
    gguf,runtime=gguf_predictions(testing,run_dir,model_root,render=cf_inputs)
    choices={"original":[next(i for i,o in enumerate(c["candidates"]) if o["action"]=="none") for c in testing],
             "current_q8":[max(range(len(p)),key=p.__getitem__) for p in (gguf[c["case_id"]] for c in testing)],
             "current_q8_guarded":[choose_with_preview(c,gguf[c["case_id"]]) for c in testing],
             "native_untrained":base[indices].mean(dim=1).argmax(-1).tolist(),
             "native_untrained_guarded":[choose_with_preview(c,p.tolist()) for c,p in
                                         zip(testing,base[indices].mean(dim=1),strict=True)],
             "trained_raw":probabilities.argmax(-1).tolist(),
             "trained_guarded":[choose_with_preview(c,p.tolist()) for c,p in zip(testing,probabilities,strict=True)],
             "measured_preview_rule":[measured_rule(c) for c in testing]}
    if old is not None:
        choices["prior_varied_scorer"]=old.argmax(-1).tolist()
    models={k:summarize_test(testing,v) for k,v in choices.items()}
    paired={f"{a}_vs_{b}":paired_strict_difference(models[a],models[b]) for a,b in (
        ("trained_raw","current_q8"),("trained_guarded","current_q8_guarded"),("trained_guarded","measured_preview_rule")
    )}
    result={"models":models,"paired_strict_comparisons":paired,"encoder":mem,"training":training,
            "checkpoint":str(checkpoint),"runtime":runtime,"ledger_hash":sha256(dataset.read_bytes()).hexdigest(),
            "selection_probabilities":{"current_q8":gguf,"trained":{c["case_id"]:v.tolist() for c,v in zip(testing,probabilities,strict=True)}},
            "test_candidate_availability":{"joint":sum(any(o["metrics"]["joint_success"] for o in c["candidates"]) for c in testing),
                "strict":sum(any(o["metrics"]["strict_new_fact"] for o in c["candidates"]) for c in testing)}}
    save_json(model_dir/"training_metadata.json",{"base":NATIVE,"dataset":str(dataset),"ledger_hash":result["ledger_hash"],
              "prompt":PROMPT,"temperature":TEMPERATURE,"rotations":ROTATIONS,"training":training})
    save_json(run_dir/"counterfact_heldout_results.json",result)
    log_event(run_dir,"counterfact_controller_completed",checkpoint=str(checkpoint))
    return result
