"""Replay selected CounterFact edits and check transfer on published zsRE."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean

from safetensors.torch import load_file
import torch

from dwsp_cf_editor import applied_edit, encode_prompt, optimize_edit
from dwsp_cf_experiment import candidate_metrics, next_distributions, nkl, score_groups, subject_key
from dwsp_models import GPUModels, MODEL_DIR, PROJECT_DIR, TARGET
from dwsp_pilot import log_event, save_json

ZSRE_URL="https://rome.baulab.info/data/dsets/zsre_mend_eval.json"


def read_counterfact_rows(run_dir, ledger_name="counterfact_candidates.jsonl"):
    path=run_dir/ledger_name
    return [json.loads(line) for line in path.open()]


def retest_counterfact(run_dir, model_root=MODEL_DIR, *, ledger_name="counterfact_candidates.jsonl",
                      comparison_name="counterfact_heldout_results.json",
                      replay_model_names=("current_q8", "current_q8_guarded", "trained_raw",
                                          "trained_guarded", "measured_preview_rule")):
    run_dir=Path(run_dir)
    comparison=json.loads((run_dir/comparison_name).read_text())
    ledger=run_dir/ledger_name
    if comparison["ledger_hash"]!=sha256(ledger.read_bytes()).hexdigest():
        raise ValueError("CounterFact ledger changed after model selection.")
    cases={row["case_id"]:row for row in read_counterfact_rows(run_dir, ledger_name) if row["split"]=="test"}
    selections={}
    for model_name in replay_model_names:
        for row in comparison["models"][model_name]["cases"]:
            if row["action"]=="edit":
                selections.setdefault(row["case_id"],{}).setdefault(row["choice"],[]).append(model_name)
    results=[]
    with GPUModels(model_root,controller=False) as models:
        torch.cuda.reset_peak_memory_stats()
        for case_id,options in selections.items():
            record=cases[case_id]
            groups=record["groups"]
            before=score_groups(models,groups)
            for kind,rows in before.items():
                for a,b in zip(rows,record["before"][kind],strict=True):
                    if abs(a["margin"]-b["margin"])>1e-5:
                        raise RuntimeError(f"Original model output changed since measurement in case {case_id}")
            baseline=next_distributions(models,groups)
            factors=load_file(str(run_dir/record["factor_file"]),device="cuda")
            for choice,controllers in options.items():
                c=record["candidates"][choice]
                edit={"layer":c["layer"],"key":factors[c["factor_id"]+".key"],"vector":factors[c["factor_id"]+".vector"]}
                with applied_edit(models,edit,c["strength"]) as delta:
                    after=score_groups(models,groups)
                    divergence=nkl(baseline,next_distributions(models,groups))
                replay=candidate_metrics(before,after,divergence)
                max_shift=max(abs(old["margin"]-new["margin"]) for k in after
                              for old,new in zip(c["scores"][k],after[k],strict=True))
                kl_shift=max(abs(a-b) for a,b in zip(divergence,c["metrics"]["counterfact_plus_kl"],strict=True))
                if max_shift>1e-5 or kl_shift>1e-6 or delta["entries_changed"]!=c["weight_change"]["entries_changed"]:
                    raise RuntimeError(f"Reapplying case {case_id}, candidate {choice} changed its measured results.")
                results.append({"case_id":case_id,"choice":choice,"controllers":controllers,"replay":replay,
                                "max_margin_difference":max_shift,"max_kl_difference":kl_shift,
                                "entries_changed":delta["entries_changed"]})
            log_event(run_dir,"counterfact_retested",case=case_id,choices=len(options))
    output={"unique_case_edits_reapplied":len(results),"edited_cases":len(selections),
            "by_controller":{key:{"reapplied":sum(key in row["controllers"] for row in results),
                                  "strict_verified":sum(key in row["controllers"] and row["replay"]["strict_new_fact"] for row in results)}
                             for key in replay_model_names},
            "max_margin_difference":max((r["max_margin_difference"] for r in results),default=0),
            "max_kl_difference":max((r["max_kl_difference"] for r in results),default=0),
            "peak_cuda_mib":round(torch.cuda.max_memory_allocated()/2**20),"rows":results}
    save_json(run_dir/"counterfact_retest.json",output)
    return output


@torch.no_grad()
def token_accuracy(models,prefix,answer,subject):
    model=models.activate("target")
    e=encode_prompt(models._tokenizer,prefix,subject,answer)
    start=e["prefix_length"]
    positions=torch.arange(start-1,e["input"].shape[1]-1,device="cuda")
    targets=e["input"][0,start:]
    predicted=model(input_ids=e["input"],use_cache=False,logits_to_keep=positions).logits[0].argmax(dim=-1)
    return predicted.eq(targets).tolist()


def run_zsre_transfer(run_dir,dataset=PROJECT_DIR/"data/zsre_mend_eval.json",model_root=MODEL_DIR):
    run_dir=Path(run_dir)
    # Fix one editor configuration using only the earlier CounterFact validation cases.
    cf=read_counterfact_rows(run_dir)
    votes={}
    for case in cf:
        if case["split"]!="validation":
            continue
        for opt in case["candidates"]:
            if opt["action"]=="edit":
                key=(opt["layer"],opt["position"],opt["strength"])
                votes.setdefault(key,[]).append(opt["metrics"])
    layer,pos,strength=max(sorted(votes),key=lambda key:(
        sum(o["joint_success"] for o in votes[key]),sum(o["strict_new_fact"] for o in votes[key]),
        -sum(o["blind_neighbors_lost"] for o in votes[key]),
    ))
    config={"layer":layer,"position":pos,"strength":strength,"selected_using":"CounterFact validation only"}
    save_json(run_dir/"zsre_transfer_protocol.json",{"seed":271114,"cases":16,"configuration":config,
              "dataset":ZSRE_URL,"scoring":"author's teacher-forced target-token top-1 accuracy; full-answer match also reported",
              "fit":"official source question only; official rephrase and locality held out"})
    data=Path(dataset).read_bytes()
    records=list(enumerate(json.loads(data)))
    random.Random(271114).shuffle(records)
    excluded={subject_key(c["subject"]) for c in cf}
    counts=Counter()
    evaluated=[]
    with GPUModels(model_root,controller=False) as models:
        for case_id,row in records:
            subject=row["subject"]
            key=subject_key(subject)
            if key in excluded:
                counts["duplicate or CounterFact subject"]+=1
                continue
            if not row["answers"] or not row["loc_ans"].strip():
                counts["empty answer"]+=1
                continue
            new=" "+row["answers"][0].strip()
            locality=" "+row["loc_ans"].strip()
            source=row["src"].rstrip()
            rephrase=row["rephrase"].rstrip()
            neighborhood=row["loc"].rstrip()+"?"
            try:
                before={"rewrite":token_accuracy(models,source,new,subject),
                        "paraphrase":token_accuracy(models,rephrase,new,subject),
                        "locality":token_accuracy(models,neighborhood,locality,subject)}
            except ValueError as error:
                if "boundary" not in str(error):
                    raise
                counts["token-boundary incompatibility"]+=1
                continue
            if all(before["rewrite"]):
                counts["canonical already fully correct"]+=1
                continue
            edit=optimize_edit(models,subject,[("rewrite",source,new,"")],[],layer,pos)
            with applied_edit(models,edit,strength) as changed:
                after={"rewrite":token_accuracy(models,source,new,subject),
                       "paraphrase":token_accuracy(models,rephrase,new,subject),
                       "locality":token_accuracy(models,neighborhood,locality,subject)}
            evaluated.append({"case_id":case_id,"subject":subject,"expected":new,"source":source,
                              "rephrase":rephrase,"locality_prompt":neighborhood,"locality_answer":locality,
                              "before":before,"after":after,"weight_change":changed})
            excluded.add(key)
            log_event(run_dir,"zsre_transfer_case",case=case_id,rewrite_all=all(after["rewrite"]),
                      paraphrase_all=all(after["paraphrase"]))
            if len(evaluated)==16:
                break
    if len(evaluated)!=16:
        raise RuntimeError(f"Expected 16 independent zsRE cases, got {len(evaluated)}")
    metrics={stage:{f"{probe}_token_accuracy":mean(mean(c[stage][probe]) for c in evaluated)
                    for probe in ("rewrite","paraphrase","locality")} for stage in ("before","after")}
    metrics["full_answer_joint"]=sum(all(row["after"]["rewrite"]) and all(row["after"]["paraphrase"]) for row in evaluated)
    metrics["strict_heldout_flip"]=sum(all(row["after"]["rewrite"]) and not all(row["before"]["paraphrase"])
                                       and all(row["after"]["paraphrase"]) and all(not a or b for a,b in
                                       zip(row["before"]["locality"],row["after"]["locality"],strict=True)) for row in evaluated)
    output={"dataset":ZSRE_URL,"sha256":sha256(data).hexdigest(),"configuration":config,"n":len(evaluated),
            "excluded":counts,"metrics":metrics,"cases":evaluated}
    save_json(run_dir/"zsre_transfer_results.json",output)
    return output
