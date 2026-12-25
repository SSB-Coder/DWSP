"""A fixed CounterFact split with measurable candidate edits and hidden evaluation probes."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

from safetensors.torch import save_file
import torch

from dwsp_cf_editor import EDITOR_SPECS, REWRITE_STEPS, applied_edit, optimize_edit
from dwsp_collect import fit_check
from dwsp_counterfact import DATASET, DATASET_URL, make_cases
from dwsp_models import GPUModels, MODEL_DIR, PROJECT_DIR, TARGET
from dwsp_pilot import log_event, save_json

SEED = 391621
SPLIT_SIZE = {"train": 32, "validation": 12, "test_a": 12, "test_b": 12}
STRENGTHS = (0.65, 1.0)


def subject_key(text):
    return " ".join(text.casefold().split())


def prior_subjects():
    result = set()
    scout = PROJECT_DIR / "runs/counterfact_rank_one_development_scout.json"
    if scout.exists():
        result.update(subject_key(row["subject"]) for row in json.loads(scout.read_text()))
    for path in (PROJECT_DIR / "runs").glob("counterfact-*/benchmark.json"):
        result.update(subject_key(case["subject"]) for case in json.loads(path.read_text())["cases"])
    return result


def split_for(subject):
    value = int.from_bytes(sha256(f"{SEED}|{subject_key(subject)}".encode()).digest()[:4], "big") % 100
    if value < 58:
        return "train"
    if value < 74:
        return "validation"
    return "test_a" if value < 87 else "test_b"


def prompt_groups(entry):
    subject, rewrite, paraphrases, neighbors, plus = make_cases(entry)
    return subject, {"rewrite": [rewrite], "seen_paraphrase": paraphrases[:1], "seen_neighbors": neighbors[:2],
                     "blind_paraphrases": paraphrases[1:], "blind_neighbors": neighbors[2:], "counterfact_plus": plus[2:]}


def score_groups(models,groups):
    all_prompts=[p for rows in groups.values() for p in rows]
    values=models.score(all_prompts,batch_size=4)
    result={}
    offset=0
    for name,rows in groups.items():
        result[name]=values[offset:offset+len(rows)]
        offset+=len(rows)
    return result


def next_distributions(models,groups):
    return models.next_token_log_probs([row[1] for row in groups["counterfact_plus"]])


def nkl(before,after):
    return [max(0.0,float((a.exp()*(a-b)).sum())) for a,b in zip(before,after,strict=True)]


def candidate_metrics(before,after,kl):
    lost=sum(a["correct"] and not b["correct"] for a,b in zip(before["blind_neighbors"],after["blind_neighbors"],strict=True))
    blind_flips=sum(not a["correct"] and b["correct"] for a,b in
                    zip(before["blind_paraphrases"],after["blind_paraphrases"],strict=True))
    preview_lost=sum(a["correct"] and not b["correct"] for a,b in zip(
        before["seen_neighbors"],after["seen_neighbors"],strict=True))
    rewrite=after["rewrite"][0]["correct"]
    paraphrase=mean(p["correct"] for p in after["blind_paraphrases"])
    qualified=bool(rewrite and paraphrase==1 and lost==0)
    return {"rewrite":rewrite, "blind_paraphrase":paraphrase, "blind_paraphrase_flips":blind_flips,
            "blind_neighborhood_score":mean(p["correct"] for p in after["blind_neighbors"]),
            "blind_neighbors_lost":lost, "counterfact_plus_score":mean(p["correct"] for p in after["counterfact_plus"]) if after["counterfact_plus"] else None,
            "counterfact_plus_kl":kl,"joint_success":qualified,"strict_new_fact":bool(qualified and blind_flips),
            "preview_margin":after["seen_paraphrase"][0]["margin"],"rewrite_margin":after["rewrite"][0]["margin"],
            "preview_neighbors_lost":preview_lost}


def preferred_candidate(candidates):
    none=next(i for i,c in enumerate(candidates) if c["action"]=="none")
    successful=[i for i,c in enumerate(candidates) if c["action"]=="edit" and c["metrics"]["joint_success"]]
    if not successful:
        return none
    return max(successful,key=lambda i:(
        candidates[i]["metrics"]["blind_paraphrase_flips"],
        candidates[i]["metrics"]["blind_neighborhood_score"],
        min(candidates[i]["metrics"]["rewrite_margin"],5.0),
        -candidates[i]["weight_change"]["relative_l2"],
    ))


def collect_case(models, entry, subject, groups, before, split, run_dir, rng):
    evaluate_kl=split.startswith("test")
    base_distribution=next_distributions(models,groups) if evaluate_kl else None
    zero_kl=[0.0] * len(groups["counterfact_plus"]) if evaluate_kl else None
    options=[{"action":"none","scores":before,"metrics":candidate_metrics(before,before,zero_kl)}]
    factors={}
    for layer,position in EDITOR_SPECS:
        edit=optimize_edit(models,subject,groups["rewrite"]+groups["seen_paraphrase"],groups["seen_neighbors"],layer,position)
        factor_id=f"layer{layer}_{position}"
        if evaluate_kl:
            factors[factor_id+".key"]=edit["key"].detach().cpu().contiguous()
            factors[factor_id+".vector"]=edit["vector"].detach().cpu().contiguous()
        for strength in STRENGTHS:
            with applied_edit(models,edit,strength) as change:
                scores=score_groups(models,groups)
                kl=nkl(base_distribution,next_distributions(models,groups)) if evaluate_kl else None
            options.append({"action":"edit","factor_id":factor_id,"layer":layer,"position":position,"strength":strength,
                            "weight_change":change,"fit_losses":edit["loss"],"key_norm":edit["key_norm"],
                            "fitted_vector_norm":edit["direction_norm"],"fit_guard_max_gate":edit["guard_gate_max"],
                            "scores":scores,"metrics":candidate_metrics(before,scores,kl)})
    rng.shuffle(options)
    label=preferred_candidate(options)
    factor_path=None
    if factors:
        path=run_dir/"test_factors"/f"{entry['case_id']}.safetensors"
        path.parent.mkdir(exist_ok=True)
        save_file(factors,str(path),metadata={"case":str(entry["case_id"]),"prompt_tokens":"canonical + official first paraphrase"})
        factor_path=str(path.relative_to(run_dir))
    return {"case_id":entry["case_id"],"split":"test" if evaluate_kl else split,"cohort":split,"subject":subject,
            "relation":entry["requested_rewrite"]["relation_id"],"new":entry["requested_rewrite"]["target_new"]["str"],
            "old":entry["requested_rewrite"]["target_true"]["str"],"groups":groups,"before":before,
            "candidates":options,"label":label,"factor_file":factor_path}


def collect_counterfact_edits(run_dir,dataset_path=DATASET,model_root=MODEL_DIR):
    run_dir=Path(run_dir)
    run_dir.mkdir(parents=True,exist_ok=True)
    output=run_dir/"counterfact_candidates.jsonl"
    if output.exists():
        raise FileExistsError(output)
    data=Path(dataset_path).read_bytes()
    records=json.loads(data)
    excluded_subjects=prior_subjects()
    rng=random.Random(SEED)
    rng.shuffle(records)
    counts=Counter()
    reason=Counter()
    subjects=set()
    eligible_ids={split:[] for split in SPLIT_SIZE}
    info=fit_check()
    start=perf_counter()
    save_json(run_dir/"protocol.json",{"seed":SEED,"source":DATASET_URL,"dataset_sha256":sha256(data).hexdigest(),
              "target":TARGET,"counts":SPLIT_SIZE,"editor_specs":EDITOR_SPECS,"strengths":STRENGTHS,
              "fitting_steps":REWRITE_STEPS,"prior_subjects_excluded":sorted(excluded_subjects),
              "input_probes":"canonical, CounterFact paraphrase 0 and neighborhood 0–1",
              "hidden_probes":"CounterFact paraphrase 1, neighborhood 2–9, and their CounterFact+ prompts",
              "strict_success":"canonical and hidden paraphrase favor new answer, hidden paraphrase flips, no previously correct hidden neighbors flip"})
    try:
        with GPUModels(model_root,controller=False) as models:
            torch.cuda.reset_peak_memory_stats()
            for record in records:
                if all(counts[key] >= wanted for key,wanted in SPLIT_SIZE.items()):
                    break
                subject,groups=prompt_groups(record)
                subject_id=subject_key(subject)
                split=split_for(subject)
                if counts[split]>=SPLIT_SIZE[split]:
                    continue
                if subject_id in excluded_subjects or subject_id in subjects:
                    reason["previous or duplicate subject"]+=1
                    continue
                try:
                    before=score_groups(models,groups)
                except ValueError as error:
                    if "boundary" not in str(error):
                        raise
                    reason["token-boundary incompatibility"]+=1
                    continue
                if before["rewrite"][0]["correct"]:
                    reason["requested answer already preferred on canonical prompt"]+=1
                    continue
                log_event(run_dir,"counterfact_edit_case_started",split=split,case=record["case_id"])
                case=collect_case(models,record,subject,groups,before,split,run_dir,rng)
                with output.open("a") as ledger:
                    ledger.write(json.dumps(case,allow_nan=False)+"\n")
                counts[split]+=1
                subjects.add(subject_id)
                eligible_ids[split].append(record["case_id"])
                log_event(run_dir,"counterfact_edit_case_collected",split=split,case=record["case_id"],
                          any_success=any(c["metrics"]["joint_success"] for c in case["candidates"]),
                          strict_candidates=sum(c["metrics"]["strict_new_fact"] for c in case["candidates"]))
            info["peak_cuda_mib"]=round(torch.cuda.max_memory_allocated()/2**20)
        if any(counts[key]!=wanted for key,wanted in SPLIT_SIZE.items()):
            raise RuntimeError(f"Unexpected cohort counts: {counts}")
    except BaseException as error:
        log_event(run_dir,"collection_failed",error=repr(error))
        raise
    save_json(run_dir/"counterfact_collection.json",{"counts":counts,"exclusions":reason,"eligible_ids":eligible_ids,
              "memory":info,"dataset_sha256":sha256(data).hexdigest(),"elapsed_seconds":round(perf_counter()-start,2),
              "utc":datetime.now(timezone.utc).isoformat()})
    return output
