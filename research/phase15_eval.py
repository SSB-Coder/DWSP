"""Blind evaluation, transfer, and independent replay of locked decisions."""
from collections import defaultdict
from pathlib import Path
import random
import sys

import torch
from safetensors.torch import load_file, save_file

from dwsp_benchmark_retest import token_accuracy
from dwsp_cf_editor import EDITOR_SPECS, applied_edit, optimize_edit
from dwsp_cf_experiment import STRENGTHS, candidate_metrics, next_distributions, nkl, score_groups, subject_key
from dwsp_collect import fit_check
from dwsp_locality import digest, projections
from dwsp_locality_mmlu import prepare, sample, score
from dwsp_locality_train import BOOLQ, features, load_model, raw_logits
from dwsp_models import GPUModels
from dwsp_pilot import save_json
from phase15_data import ROOT, OLD, SEED, ZS, apply_and_score, enrich, factor_edit, progress, read, rows
from phase15_train import VERSIONS


def prepare_zs():
    fit_check()
    data=Path("data/zsre_mend_eval.json")
    retired=read(Path("runs/counterfact-ranked-20261213T165909Z/zsre_transfer_results.json"))
    assert digest(data)==retired["sha256"]
    excluded={subject_key(c["subject"]) for split in ("train","val","test") for c in rows(split)}
    excluded.update(subject_key(c["subject"]) for c in retired["cases"])
    records=list(enumerate(read(data)))
    random.Random(SEED).shuffle(records)
    # Unrelated reference prompts are disjoint from the scored transfer records.
    refs=[q["src"].rstrip() for _,q in records[-6:]]
    count=0
    with GPUModels(controller=False) as models:
        models.activate("target")
        for ident,r in records[:-6]:
            subject=r["subject"]
            key=subject_key(subject)
            if key in excluded or not r["answers"] or not r["loc_ans"].strip():
                continue
            prefix=r["src"].rstrip()
            new=r["answers"][0].strip()
            old=(r.get("pred") or "").strip()
            if not old or old.casefold()==new.casefold():
                old=(r.get("alt") or "").strip()
            if not new or not old or old.casefold()==new.casefold():
                continue
            prompt=("source",prefix," "+new," "+old)
            try:
                before=models.score([prompt])
                if all(token_accuracy(models,prefix," "+new,subject)):
                    continue
                for text,answer in [(r["rephrase"].rstrip(),new),(r["loc"].rstrip()+"?",r["loc_ans"].strip())]:
                    ids=models._tokenizer.encode(text,add_special_tokens=False)
                    joined=models._tokenizer.encode(text+" "+answer,add_special_tokens=False)
                    if joined[:len(ids)]!=ids or len(joined)==len(ids):
                        raise ValueError("boundary")
            except ValueError as exc:
                if "boundary" in str(exc):
                    continue
                raise
            path=ROOT/"zs"/f"{count:04}.json"
            if not path.exists():
                c={"case_id":ident,"subject":subject,"old":old,"new":new,"relation":"zsRE",
                   "groups":{"rewrite":[prompt],"seen_paraphrase":[]},
                   "before":{"rewrite":before,"seen_paraphrase":before},
                   "candidates":[{"action":"none"}],"reference_prompts":refs}
                factors={}
                fitted=[]
                for layer,pos in EDITOR_SPECS:
                    edit=optimize_edit(models,subject,[prompt],[],layer,pos)
                    fitted.append(edit)
                    name=f"layer{layer}_{pos}"
                    for k in ("key","vector"):
                        factors[name+"."+k]=edit[k].detach().cpu().contiguous()
                estimates=projections(models,fitted,refs,old,new)
                for j,((layer,pos),edit) in enumerate(zip(EDITOR_SPECS,fitted,strict=True)):
                    for strength in STRENGTHS:
                        forecast=[{"margin":w["margin"],"shift":w["slopes"][j]*strength,
                                   "overlap":w["overlap"][j]*strength} for w in estimates]
                        c["candidates"].append({"action":"edit","layer":layer,"position":pos,"strength":strength,
                            "factor_id":f"layer{layer}_{pos}","key_norm":edit["key_norm"],
                            "fitted_vector_norm":edit["direction_norm"],"forecast":forecast})
                enrich(models,c,{k:v.cuda() for k,v in factors.items()})
                c["factor_file"]=f"factors/zs_{ident}.safetensors"
                save_file(factors,str(ROOT/c["factor_file"]))
                save_json(path,c)
            assert read(path)["case_id"]==ident
            excluded.add(key)
            count+=1
            progress("zs_inputs",count=count)
            if count==ZS:
                break
    assert count==ZS


def locked(kind):
    for path,h in read(ROOT/"locked.json").items():
        assert digest(Path(path))==h, path
    cases=rows(kind)
    decisions=read(ROOT/f"{kind}_decisions.json")
    for c,d in zip(cases,decisions,strict=True):
        assert c["case_id"]==d["id"] and digest(ROOT/c["factor_file"])==d["factor_sha256"]
        if kind=="test":
            hidden={x[1] for k in ("blind_neighbors","blind_paraphrases") for x in c["groups"][k]}
            assert not hidden.intersection(c["reference_prompts"])
    return cases,decisions


def evaluate():
    fit_check()
    cases,_=locked("test")
    with GPUModels(controller=False) as models:
        for i,c in enumerate(cases):
            path=ROOT/"outcomes"/f"{i:04}.json"
            if not path.exists():
                factors=load_file(str(ROOT/c["factor_file"]),device="cuda")
                save_json(path,apply_and_score(models,c,factors,True))
            assert read(path)["case_id"]==c["case_id"]
            progress("evaluated",count=i+1)


def selected(d):
    return sorted({d[v][mode] for v in VERSIONS for mode in ("matched","natural")}-{d["skip"]})


def replay():
    fit_check()
    cases,decisions=locked("test")
    n=0
    with GPUModels(controller=False) as models:
        for i,(case,d) in enumerate(zip(cases,decisions,strict=True)):
            path=ROOT/"replay"/f"{i:04}.json"
            if not path.exists():
                c=read(ROOT/"outcomes"/path.name)
                assert c["case_id"]==case["case_id"]
                checks=[]
                if selected(d):
                    groups=c["groups"]
                    before=score_groups(models,groups)
                    baseline=next_distributions(models,groups)
                    factors=load_file(str(ROOT/c["factor_file"]),device="cuda")
                    for idx in selected(d):
                        o=c["candidates"][idx]
                        with applied_edit(models,factor_edit(o,factors),o["strength"]) as change:
                            after=score_groups(models,groups)
                            kl=nkl(baseline,next_distributions(models,groups))
                        delta=max(abs(x["margin"]-y["margin"]) for measured,expected in
                                  [(before,c["before"]),(after,o["scores"])] for g in groups
                                  for x,y in zip(measured[g],expected[g],strict=True))
                        kl_delta=max(abs(x-y) for x,y in zip(kl,o["metrics"]["counterfact_plus_kl"],strict=True))
                        m=candidate_metrics(before,after,kl)
                        assert delta<=1e-5 and kl_delta<=1e-6
                        assert change["entries_changed"]==o["weight_change"]["entries_changed"]
                        for key in ("strict_new_fact","blind_neighbors_lost","rewrite","blind_paraphrase"):
                            assert m[key]==o["metrics"][key]
                        checks.append(dict(choice=idx,margin_drift=delta,kl_drift=kl_delta,metrics=m))
                save_json(path,dict(id=c["case_id"],checks=checks))
            saved=read(path)
            assert saved["id"]==d["id"] and [q["choice"] for q in saved["checks"]]==selected(d)
            n+=len(saved["checks"])
            progress("replay",count=i+1,distinct_edits=n)


def transfer():
    fit_check()
    records=read(Path("data/zsre_mend_eval.json"))
    cases,decisions=locked("zs")
    result=[]
    with GPUModels(controller=False) as models:
        for c,d in zip(cases,decisions,strict=True):
            r=records[c["case_id"]]
            def measure():
                return {"rewrite":token_accuracy(models,r["src"].rstrip()," "+c["new"],c["subject"]),
                        "rephrase":token_accuracy(models,r["rephrase"].rstrip()," "+c["new"],c["subject"]),
                        "locality":token_accuracy(models,r["loc"].rstrip()+"?"," "+r["loc_ans"].strip(),c["subject"])}
            baseline=measure()
            scores={str(d["skip"]):baseline}
            factors=load_file(str(ROOT/c["factor_file"]),device="cuda")
            for idx in selected(d):
                o=c["candidates"][idx]
                with applied_edit(models,factor_edit(o,factors),o["strength"]):
                    scores[str(idx)]=measure()
            result.append(dict(id=d["id"],before=baseline,choices=scores))
            progress("zs_transfer",count=len(result))
    save_json(ROOT/"zs_outcomes.json",result)


def boolq():
    sys.path.insert(0,".cache/boolq-reader")
    import duckdb
    assert digest(BOOLQ)==read(OLD/"boolq.json")["source_sha256"]
    data=duckdb.sql("SELECT passage, question, answer FROM 'data/boolq_validation.parquet'").fetchall()
    assert len(data)==3270
    order=sorted(range(len(data)),key=lambda i:len(data[i][0]))
    model=load_model()
    requests=[(data[i][0],data[i][1].rstrip("?")+"?") for i in order]
    x=features(model,requests,"boolq_inputs",batch_size=6)
    y=torch.tensor([data[i][2] for i in order])
    result={"ids":order,"gold":y.tolist(),"scores":{}}
    specs=read(ROOT/"checkpoints.json")
    for version in ("base",*VERSIONS):
        if version!="base":
            spec=specs[version]
            assert digest(Path(spec["weights"]))==spec["sha256"]
            model.head.scorer.load_state_dict(load_file(spec["weights"]))
        p=torch.cat([raw_logits(model.head.scorer,b.cuda()).sigmoid().cpu() for b in x.split(64)])
        result["scores"][version]=dict(right=int(((p>=.5)==y).sum()),yes=p.tolist())
    save_json(ROOT/"boolq.json",result)
    progress("boolq",count=len(order))


def mmlu():
    fit_check()
    cases,decisions=locked("test")
    chosen=defaultdict(list)
    for name in VERSIONS:
        ranked=[(i,d[name]["matched"]) for i,d in enumerate(decisions) if d[name]["matched"]!=d["skip"]]
        assert len(ranked)==100
        for item in random.Random(SEED).sample(ranked,10):
            chosen[item].append(name)
    items=sample()
    with GPUModels(controller=False) as models:
        model=models.activate("target")
        batches,letters=prepare(models._tokenizer,items)
        original=score(model,batches,letters)
        gold=[q["gold"] for q in items]
        results=[]
        for (i,index),policies in sorted(chosen.items()):
            c=cases[i]
            path=ROOT/"general"/f"{i}_{index}.json"
            if not path.exists():
                factors=load_file(str(ROOT/c["factor_file"]),device="cuda")
                o=c["candidates"][index]
                with applied_edit(models,factor_edit(o,factors),o["strength"]):
                    prediction=score(model,batches,letters)
                save_json(path,dict(id=c["case_id"],choice=index,policies=policies,predicted=prediction))
            row=read(path)
            assert row["id"]==c["case_id"] and row["policies"]==policies
            results.append(row)
            progress("mmlu",count=len(results),total=len(chosen))
        assert score(model,batches,letters)==original
    save_json(ROOT/"mmlu.json",dict(ids=[t["id"] for t in items],gold=gold,baseline=original,results=results))


if __name__=="__main__":
    {"zs_inputs":prepare_zs,"evaluate":evaluate,"replay":replay,"zs_transfer":transfer,
     "boolq":boolq,"mmlu":mmlu}[sys.argv[1]]()

