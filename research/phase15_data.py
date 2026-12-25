"""Reversible CounterFact edits and pre-edit sensitivity estimates for Phase 15."""
import json
from collections import defaultdict
from pathlib import Path
import random

import torch
from safetensors.torch import load_file
import dwsp_locality as prior
from dwsp_cf_editor import EDITOR_SPECS, applied_edit, optimize_edit
from dwsp_cf_experiment import candidate_metrics, prior_subjects, prompt_groups, subject_key, score_groups, next_distributions, nkl
from dwsp_collect import fit_check
from dwsp_counterfact import DATASET
from dwsp_locality import digest, lines
from dwsp_models import GPUModels, MODEL_DIR
from dwsp_pilot import save_json

ROOT = Path("runs/phase15")
OLD = Path("runs/locality-20261214")
MODELS = MODEL_DIR / "DWSP-d1-omni-600M-scorer" / ROOT.name
SEED = 150274
SEEDS = (1531, 1537, 1543)
SIZES = {"train":400, "val":80, "test":200}
ZS = 40
prior.RUN = ROOT


def read(path):
    return json.loads(path.read_text())


def progress(stage, **details):
    if stage in ("mmlu","zs_transfer") and details["count"]%10 and details["count"]!=details.get("total"):
        return
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("0::")[-1].strip().lstrip("/")
    stats = {name:(group/name).read_text().strip() for name in
             ("memory.events","memory.max","memory.peak","memory.swap.max")}
    assert int(stats["memory.max"]) <= 5*1024**3 and stats["memory.swap.max"]=="0"
    details["gpu_peak_mib"] = round(torch.cuda.max_memory_allocated()/2**20)
    save_json(ROOT/(stage+"_status.json"),dict(details,scope=stats))
    print(stage, details,flush=True)


def rows(split):
    items = [read(path) for path in sorted((ROOT/split).glob("*.json"))]
    assert len(items)==(ZS if split=="zs" else SIZES[split])
    return items


def factor_edit(o, factors):
    name = o["factor_id"]
    return dict(layer=o["layer"],key=factors[name+".key"],vector=factors[name+".vector"])


def sensitivity(models, edits, prompts):
    """Derivative of the full answer margin at zero, including all completion tokens."""
    model = models.activate("target")
    tok = models._tokenizer
    estimates = []
    for _, prefix, new, old in prompts:
        start = len(tok.encode(prefix,add_special_tokens=False))
        tokens = [tok.encode(prefix+s,add_special_tokens=False) for s in (new,old)]
        length = max(map(len,tokens))
        ids = torch.tensor([t+[tok.pad_token_id]*(length-len(t)) for t in tokens], device="cuda")
        scales = torch.zeros(len(edits), device="cuda", requires_grad=True)
        hooks, gates = [], []
        for i,edit in enumerate(edits):
            def tap(module,args,out,e=edit,j=i):
                g = args[0].detach().float() @ e["key"]
                gates.append(float(g[0,:start].abs().max()))
                return out + (scales[j] * g.unsqueeze(-1)*e["vector"]).to(out.dtype)
            hooks.append(models.layers()[edit["layer"]].mlp.down_proj.register_forward_hook(tap))
        try:
            logits = model(input_ids=ids,use_cache=False,logits_to_keep=length-start+1).logits.float()
            probs = logits[:,:-1].log_softmax(-1).gather(-1,ids[:,start:,None]).squeeze(-1)
            margin = probs[0,:len(tokens[0])-start].mean()-probs[1,:len(tokens[1])-start].mean()
            slopes = torch.autograd.grad(margin,scales)[0]
            estimates.append((float(margin.detach()),slopes.tolist(),gates))
        finally:
            for h in hooks:
                h.remove()
    return estimates


def enrich(models,c,factors):
    proposals = [factor_edit({"layer":layer,"factor_id":f"layer{layer}_{pos}"},factors)
                 for layer,pos in EDITOR_SPECS]
    estimates = sensitivity(models, proposals, c["groups"]["rewrite"]+c["groups"]["seen_paraphrase"])
    for o in c["candidates"]:
        if o["action"]=="none":
            continue
        j = EDITOR_SPECS.index((o["layer"],o["position"]))
        o["target_estimates"] = [{"baseline":base,"gain":slope[j]*o["strength"],"gate":gate[j]*o["strength"]}
                                 for base,slope,gate in estimates]
    return c


def apply_and_score(models,c,factors,plus):
    groups = {k:v for k,v in c["groups"].items() if plus or k!="counterfact_plus"}
    if not plus:
        groups["counterfact_plus"] = []
    before = score_groups(models,groups)
    c["before"] = before
    base = next_distributions(models,groups) if plus else None
    for o in c["candidates"]:
        if o["action"]=="none":
            after, kl = before, [0.]*len(groups["counterfact_plus"])
        else:
            with applied_edit(models,factor_edit(o,factors),o["strength"]) as change:
                after = score_groups(models,groups)
                kl = nkl(base,next_distributions(models,groups)) if plus else None
            o["weight_change"] = change
        o["scores"] = after
        o["metrics"] = candidate_metrics(before,after,kl)
    return c


def previous_rows():
    for i in range(92):
        c=read(OLD/f"dev_{i:03}.json")
        source = prior.SOURCES[0 if i<68 else 1].parent
        yield c,source
    for c in lines(OLD/"counterfact_candidates.jsonl"):
        yield c,OLD


def restore_factors(models,c,source):
    if c.get("factor_file"):
        return load_file(str(source/c["factor_file"]),device="cuda")
    result={}
    g=c["groups"]
    for layer,pos in EDITOR_SPECS:
        edit=optimize_edit(models,c["subject"],g["rewrite"]+g["seen_paraphrase"],g["seen_neighbors"],layer,pos)
        key=f"layer{layer}_{pos}"
        for k in ("key","vector"):
            result[key+"."+k]=edit[k].detach().contiguous()
        original=next(o for o in c["candidates"] if o.get("layer")==layer)
        assert abs(original["fitted_vector_norm"]-edit["direction_norm"])<0.01
    return result


def collect():
    for name in (*SIZES,"factors","zs","outcomes","replay","general"):
        (ROOT/name).mkdir(parents=True,exist_ok=True)
    preflight=fit_check()
    progress("collect",completed=0)
    data=json.loads(DATASET.read_bytes())
    assert digest(DATASET)==read(OLD/"protocol.json")["dataset_sha256"]
    random.Random(SEED).shuffle(data)
    historical=list(previous_rows())
    excluded=prior_subjects() | {subject_key(c["subject"]) for c,_ in historical}
    # Reserve a separate reference pool so its canonical subjects cannot be test items.
    reference=defaultdict(list)
    cutoff=len(data)//2
    reference_subjects=set()
    for record in data[cutoff:]:
        req=record["requested_rewrite"]
        name=subject_key(req["subject"])
        reference_subjects.add(name)
        reference[req["relation_id"],req["target_true"]["str"]].append((req["prompt"].format(req["subject"]).rstrip(),name))
    excluded |= reference_subjects
    old_references={p.casefold().strip() for c,_ in historical for p in c["reference_prompts"]}
    spec={"seed":SEED,"seeds":SEEDS,"counts":SIZES,"zsre":ZS,"dataset":digest(DATASET),"preflight":preflight,
          "primary":"top 100 cases per controller, strict flips with no hidden neighbor regressions",
          "secondary":"own validation cutoffs, full-prompt ROME scores, CounterFact+, benefit and damage AUROC",
          "transfer":"40 separate zsRE cases, full BoolQ dev, MMLU-Pro 140 items on 10 seeded matched edits per controller",
          "selection":"validation strict count minus harmful count then lost neighbors and validation loss",
          "target":"benefit AUROC >= .70, harm AUROC >= .75, strict/edited >= .40, harmful/edited <= .35, neighbor accuracy >= .85"}
    if not (ROOT/"protocol.json").exists():
        save_json(ROOT/"protocol.json",spec)
    with GPUModels(controller=False) as models:
        models.activate("target")
        for i,(c,source) in enumerate(historical):
            path=ROOT/"train"/f"{i:04}.json"
            if not path.exists():
                factors=restore_factors(models,c,source)
                c["split"]="train"
                c["origin"]=str(source)
                save_json(path,enrich(models,c,factors))
            progress("collect",completed=i+1,subset="historical")
        remaining=[(s,i) for s,n in SIZES.items() for i in range(140 if s=="train" else 0,n)]
        pending=[]
        for s,i in remaining:
            path=ROOT/s/f"{i:04}.json"
            if path.exists():
                excluded.add(subject_key(read(path)["subject"]))
            else:
                pending.append((s,i,path))
        if not pending:
            return
        accepted=0
        for record in data[:cutoff]:
            subject,g=prompt_groups(record)
            name=subject_key(subject)
            if name in excluded or g["rewrite"][0][1].casefold().strip() in old_references:
                continue
            if len(g["blind_neighbors"])!=8 or len(g["blind_paraphrases"])!=1:
                continue
            tok=models._tokenizer
            def encode(text):
                return tok.encode(text,add_special_tokens=False)
            if any(encode(p+s)!=encode(p)+encode(s) for group in g.values() for _,p,a,b in group for s in (a,b)):
                continue
            if set(r[1] for r in g["seen_neighbors"]) & set(r[1] for r in g["blind_neighbors"]):
                continue
            before={k:models.score(g[k],batch_size=4) for k in ("rewrite","seen_paraphrase","seen_neighbors")}
            if before["rewrite"][0]["correct"]:
                continue
            split,i,path=pending[accepted]
            req=record["requested_rewrite"]
            c={"case_id":record["case_id"],"subject":subject,"old":req["target_true"]["str"],
               "new":req["target_new"]["str"],"relation":req["relation_id"],"before":before,
               "groups":g,"split":split,"cohort":"test_a" if i<100 else "test_b"}
            prior.build(models,c,reference,random.Random(SEED+c["case_id"]))
            factors=load_file(str(ROOT/c["factor_file"]),device="cuda")
            enrich(models,c,factors)
            if split!="test":
                apply_and_score(models,c,factors,False)
            save_json(path,c)
            excluded.add(name)
            accepted+=1
            progress("collect",completed=680-len(pending)+accepted,subset=split)
            if accepted==len(pending):
                break
        assert accepted==len(pending)


if __name__=="__main__":
    collect()

