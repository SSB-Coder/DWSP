"""Pre-edit estimates using the unmodified Qwen model and prior CounterFact outcomes."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

from safetensors.torch import load_file, save_file
import torch

from dwsp_cf_editor import EDITOR_SPECS, optimize_edit
from dwsp_cf_experiment import prior_subjects, prompt_groups, subject_key, STRENGTHS
from dwsp_collect import fit_check
from dwsp_counterfact import DATASET
from dwsp_models import GPUModels, MODEL_DIR
from dwsp_pilot import save_json

RUN = Path("runs/locality-20261214")
DIRECT = Path("runs/counterfact-direct-20261213")
SOURCES = [Path("runs/counterfact-ranked-20261213T165909Z/counterfact_candidates.jsonl"),
           DIRECT / "fresh_counterfact.jsonl"]
CHECKPOINT = MODEL_DIR / "DWSP-d1-omni-600M-scorer" / RUN.name
SEED = 542619
NTEST = 48


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def progress(stage, **values):
    print(stage, values, flush=True)
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("0::")[-1].strip().lstrip("/")
    if (group / "memory.events").exists():
        values["scope"] = {k: (group/k).read_text().strip() for k in
                           ("memory.events", "memory.max", "memory.peak", "memory.swap.max")}
    save_json(RUN / (stage + "_progress.json"), values)


def projections(models, edits, prefixes, old, new):
    """Differentiate first-token margins at zero edit strength. The weights stay frozen."""
    model = models.activate("target")
    tok = models._tokenizer
    old_id, new_id = [tok.encode(" " + s.strip(), add_special_tokens=False)[0] for s in (old, new)]
    rows = []
    for prefix in prefixes:
        x = tok(prefix, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        scale = torch.zeros(len(edits), device="cuda", requires_grad=True)
        overlap = []
        handles = []
        for index, edit in enumerate(edits):
            def tap(module, args, output, i=index, e=edit):
                gate = args[0].detach().float() @ e["key"]
                overlap.append(float(gate.abs().max()))
                return output + (scale[i] * gate.unsqueeze(-1) * e["vector"]).to(output.dtype)
            handles.append(models.layers()[edit["layer"]].mlp.down_proj.register_forward_hook(tap))
        try:
            logits = model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            margin = logits[old_id] - logits[new_id]
            slopes = torch.autograd.grad(margin, scale)[0].tolist()
            rows.append({"prefix": prefix, "margin": float(margin.detach()), "slopes": slopes, "overlap": overlap})
        finally:
            for handle in handles:
                handle.remove()
    return rows


def build(models, c, pool, rng, source=None):
    groups = c["groups"]
    factors = {}
    edits = []
    loaded = source and c.get("factor_file")
    if loaded:
        factors = load_file(str(source.parent / c["factor_file"]), device="cuda")
    for layer, position in EDITOR_SPECS:
        code = f"layer{layer}_{position}"
        if not loaded:
            fit = optimize_edit(models, c["subject"], groups["rewrite"] + groups["seen_paraphrase"],
                                groups["seen_neighbors"], layer, position)
            factors[code+".key"] = fit["key"].detach().contiguous()
            factors[code+".vector"] = fit["vector"].detach().contiguous()
        edits.append({"layer":layer, "key":factors[code+".key"], "vector":factors[code+".vector"]})
    if source is None:
        path = RUN / "factors" / f"{c['case_id']}.safetensors"
        save_file({k:v.cpu() for k,v in factors.items()}, str(path))
        c["factor_file"] = str(path.relative_to(RUN))
        options = [{"action":"none"}]
        for (layer, pos), e in zip(EDITOR_SPECS, edits, strict=True):
            for strength in STRENGTHS:
                options.append({"action":"edit", "layer":layer, "position":pos, "strength":strength,
                                "factor_id":f"layer{layer}_{pos}", "key_norm":float(e["key"].norm()),
                                "fitted_vector_norm":float(e["vector"].norm()), "fit_guard_max_gate":0.})
        rng.shuffle(options)
        c["candidates"] = options
    forbidden = {row[1].strip().casefold() for rows in groups.values() for row in rows}
    extras = []
    for prefix, subject in pool[(c["relation"], c["old"])]:
        if prefix.casefold() in forbidden or subject == subject_key(c["subject"]):
            continue
        if prefix not in extras:
            extras.append(prefix)
        if len(extras) == 4:
            break
    seen = [x[1] for x in groups["seen_neighbors"]]
    forecasts = projections(models, edits, seen + extras, c["old"], c["new"])
    if source is None:
        # Reproduce the previous controller's input on the last 32 positions of each guard.
        from dwsp_cf_editor import capture_inputs, encode_prompt
        examples = [encode_prompt(models._tokenizer, prefix, c["subject"]) for prefix in seen]
        for i, e in enumerate(edits):
            vals = capture_inputs(models.activate("target"), models.layers()[e["layer"]].mlp.down_proj, examples)
            overlap = max(float((v[-32:] @ e["key"]).abs().max()) for v in vals)
            for o in c["candidates"]:
                if o.get("layer") == e["layer"]:
                    o["fit_guard_max_gate"] = overlap
    for o in c["candidates"]:
        if o["action"] == "none":
            continue
        i = EDITOR_SPECS.index((o["layer"], o["position"]))
        if abs(o["key_norm"] - float(edits[i]["key"].norm())) > 1e-4:
            raise ValueError("Regenerated key differs from the training ledger")
        if abs(o["fitted_vector_norm"] - float(edits[i]["vector"].norm())) > 0.01:
            raise ValueError("Regenerated vector differs from the training ledger")
        o["forecast"] = [{"margin":f["margin"], "shift":f["slopes"][i]*o["strength"],
                          "overlap":f["overlap"][i]*o["strength"]} for f in forecasts]
    c["reference_prompts"] = seen + extras
    return c


def collect():
    RUN.mkdir(exist_ok=True)
    (RUN / "factors").mkdir(exist_ok=True)
    info = fit_check()
    assert digest(DATASET) == "d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f"
    data = json.loads(DATASET.read_bytes())
    rng = random.Random(SEED)
    rng.shuffle(data)
    pool = defaultdict(list)
    for entry in data:
        request = entry["requested_rewrite"]
        pool[request["relation_id"], request["target_true"]["str"]].append(
            (request["prompt"].format(request["subject"]).rstrip(), subject_key(request["subject"])))
    old = [(src,c) for src in SOURCES for c in lines(src)]
    excluded = prior_subjects() | {subject_key(c["subject"]) for _,c in old}
    assert len({subject_key(c["subject"]) for _,c in old}) == 92
    save_json(RUN/"protocol.json", {"seed":SEED, "dataset_sha256":digest(DATASET), "memory":info,
              "n_test":NTEST, "prior":{str(p):digest(p) for p in SOURCES},
              "train":80, "validation":12, "excluded_subjects":sorted(excluded),
              "primary":"Compare top 24 of 48 per policy for strict successes and prior-correct hidden neighbor losses",
              "strict":"canonical win, held-out paraphrase flips and zero hidden neighbor losses",
              "inputs":"unmodified Qwen, first paraphrase, two neighbors, up to four additional relation-matched source prompts",
              "held_out":"second paraphrase and remaining eight neighborhood prompts",
              "timing":"freeze all choices and scores before applying any test edit"})
    with GPUModels(controller=False) as models:
        models.activate("target")
        for i,(src,c) in enumerate(old):
            path = RUN / f"dev_{i:03}.json"
            if not path.exists():
                save_json(path, build(models, c, pool, rng, src))
            progress("development", count=i+1, peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
        count = 0
        for entry in data:
            subject, groups = prompt_groups(entry)
            key = subject_key(subject)
            if key in excluded:
                continue
            request = entry["requested_rewrite"]
            try:
                before = {k:models.score(groups[k],batch_size=4) for k in ("rewrite","seen_paraphrase","seen_neighbors")}
            except ValueError as exc:
                if "boundary" in str(exc):
                    continue
                raise
            if before["rewrite"][0]["correct"]:
                continue
            tok = models._tokenizer
            if any(tok.encode(p+s,add_special_tokens=False) != tok.encode(p,add_special_tokens=False)+tok.encode(s,add_special_tokens=False)
                   for rows in groups.values() for _,p,a,b in rows for s in (a,b)):
                continue
            c = {"case_id":entry["case_id"],"subject":subject,"old":request["target_true"]["str"],
                 "new":request["target_new"]["str"],"relation":request["relation_id"],"before":before,
                 "groups":groups,"split":"test","cohort":"test_a" if count < NTEST//2 else "test_b"}
            path = RUN / f"test_{count:03}.json"
            if not path.exists():
                save_json(path, build(models,c,pool,random.Random(SEED+entry["case_id"])))
            assert json.loads(path.read_text())["case_id"] == entry["case_id"]
            excluded.add(key)
            count += 1
            progress("prospective", count=count, peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
            if count == NTEST:
                break
        assert count == NTEST


if __name__ == "__main__":
    collect()

