"""Apply edits only after freezing both policies. Evaluate every proposal for calibration."""
import json
from statistics import mean
import sys

import numpy as np
from safetensors.torch import load_file
import torch

from dwsp_benchmark_retest import retest_counterfact
from dwsp_cf_editor import applied_edit
from dwsp_cf_experiment import candidate_metrics, score_groups, nkl, next_distributions, subject_key
from dwsp_cf_train import summarize_test
from dwsp_collect import fit_check
from dwsp_locality import RUN, NTEST, SEED, progress, digest
from dwsp_locality_train import cases, labels
from dwsp_models import GPUModels
from dwsp_pilot import save_json

POLICIES = ("previous","locality")


def read_lock():
    lock = json.loads((RUN/"locked.json").read_text())
    assert digest(RUN/"decisions.json") == lock["decisions"]
    assert [digest(f) for f in sorted(RUN.glob("test_[0-9]*.json"))] == lock["test_files"]
    decisions = json.loads((RUN/"decisions.json").read_text())
    records = cases("test")
    prior = json.loads((RUN/"protocol.json").read_text())
    assert not set(prior["excluded_subjects"]) & {subject_key(r["subject"]) for r in records}
    assert len({subject_key(r["subject"]) for r in records}) == NTEST
    for r,d in zip(records, decisions, strict=True):
        assert r["case_id"] == d["case_id"] and digest(RUN/r["factor_file"]) == d["factor_hash"]
        assert len(r["groups"]["blind_neighbors"]) == 8 and len(r["groups"]["blind_paraphrases"]) == 1
        hidden = {x[1] for group in ("blind_neighbors","blind_paraphrases") for x in r["groups"][group]}
        assert not hidden.intersection(r["reference_prompts"])
    return records, decisions


def evaluate():
    records, _ = read_lock()
    fit_check()
    with GPUModels(controller=False) as models:
        for i,r in enumerate(records):
            path = RUN / f"applied_{i:03}.json"
            if path.exists():
                assert json.loads(path.read_text())["case_id"] == r["case_id"]
                continue
            groups = r["groups"]
            before = score_groups(models, groups)
            base = next_distributions(models, groups)
            r["before"] = before
            factors = load_file(str(RUN/r["factor_file"]),device="cuda")
            for o in r["candidates"]:
                if o["action"] == "none":
                    after, kl = before, [0.]*len(base)
                else:
                    key = o["factor_id"]
                    edit = {"layer":o["layer"], "key":factors[key+".key"], "vector":factors[key+".vector"]}
                    with applied_edit(models, edit, o["strength"]) as change:
                        after = score_groups(models,groups)
                        kl = nkl(base,next_distributions(models,groups))
                    o["weight_change"] = change
                o["metrics"] = candidate_metrics(before,after,kl)
                o["scores"] = after
            save_json(path,r)
            progress("evaluated",count=i+1,peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    ledger = RUN / "counterfact_candidates.jsonl"
    with ledger.open("w") as file:
        for path in sorted(RUN.glob("applied_*.json")):
            file.write(json.dumps(json.loads(path.read_text()),allow_nan=False)+"\n")
    summarize()


def selective(records, decisions, policy, k):
    selected = [r["candidates"][d[policy]["choice"]] for r,d in zip(records,decisions,strict=True)
                if d[policy]["rank"] <= k]
    return {"edits":k, "strict":sum(o["metrics"]["strict_new_fact"] for o in selected),
            "harmful":sum(o["metrics"]["blind_neighbors_lost"]>0 for o in selected),
            "lost":sum(o["metrics"]["blind_neighbors_lost"] for o in selected)}


def auc(y,p):
    positive,negative = p[y==1],p[y==0]
    if not len(positive) or not len(negative):
        return None
    return float(((positive[:,None]>negative) + 0.5*(positive[:,None]==negative)).mean())


def summarize():
    _, decisions = read_lock()
    ledger = RUN/"counterfact_candidates.jsonl"
    records = [json.loads(s) for s in ledger.read_text().splitlines()]
    assert [r["case_id"] for r in records] == [d["case_id"] for d in decisions]
    choices = {"original":[d["skip"] for d in decisions]}
    for name in POLICIES:
        for kind in ("natural","matched"):
            choices[name+"_"+kind] = [d[name][kind] for d in decisions]
    result = {"ledger_hash":digest(ledger),"models":{},"coverage":{},"prediction":{}}
    for name,picks in choices.items():
        stats = summarize_test(records,picks)
        selected = [c["candidates"][i] for c,i in zip(records,picks,strict=True)]
        stats["harmful"] = sum(o["metrics"]["blind_neighbors_lost"]>0 for o in selected)
        stats["prior_correct_kept"] = sum(x["correct"] for c in records for x in c["before"]["blind_neighbors"]) - stats["blind_neighbors_lost"]
        for key,groups in [("paraphrase",("seen_paraphrase","blind_paraphrases")),
                           ("neighborhood",("seen_neighbors","blind_neighbors"))]:
            stats["all_"+key] = mean(s["correct"] for o in selected for g in groups for s in o["scores"][g])
        rates = [stats["rewrite"],stats["all_paraphrase"],stats["all_neighborhood"]]
        stats["all_harmonic_mean"] = 3/sum(1/x for x in rates) if min(rates)>0 else 0.
        result["models"][name] = stats
    for name in POLICIES:
        result["coverage"][name] = [selective(records,decisions,name,k) for k in range(NTEST+1)]
    y = labels(records).numpy()
    tr = labels([c for c in cases("dev") if c["split"]!="validation"]).numpy().mean(axis=(0,1))
    for index,key in enumerate(("benefit","risk")):
        p = np.array([[r[key] for r in d["forecasts"]] for d in decisions])
        truth = y[:,:,index]
        result["prediction"][key] = {"n":int(p.size),"positive":int(truth.sum()),"auc":auc(truth,p),
                                     "brier":float(((truth-p)**2).mean()),
                                     "constant_train_brier":float(((truth-tr[index])**2).mean())}
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0,len(records),size=(5000,len(records)))
    result["paired"] = {}
    for key in ("strict_new_fact","blind_neighbors_lost"):
        metrics = [np.array([c["candidates"][d[name]["choice"]]["metrics"][key]
                             for c,d in zip(records,decisions,strict=True)],dtype=float) for name in POLICIES]
        # Preserve the same edit budget by recomputing each policy's top half in each resample.
        values = []
        for name, outcomes in zip(POLICIES,metrics,strict=True):
            ranks = np.array([d[name]["rank"] for d in decisions])
            subset = np.argsort(ranks[indices],axis=1)[:,:NTEST//2]
            values.append(np.take_along_axis(outcomes[indices],subset,axis=1).sum(axis=1))
        result["paired"][key] = {"new_minus_previous_95pct":np.percentile(values[1]-values[0],[2.5,97.5]).tolist()}
    save_json(RUN/"comparison.json",result)


def replay():
    read_lock()
    fit_check()
    result = retest_counterfact(RUN,comparison_name="comparison.json",
                                replay_model_names=tuple(name+"_"+kind for name in POLICIES for kind in ("natural","matched")))
    progress("replay",count=result["unique_case_edits_reapplied"],max_drift=result["max_margin_difference"])


if __name__ == "__main__":
    {"evaluate":evaluate,"replay":replay, "summarize":summarize}[sys.argv[1]]()

