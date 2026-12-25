"""Independent d1 yes/no estimates for generalization and spillover, before editing."""
import json
from pathlib import Path
from statistics import mean
import sys

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F
from transformers import AutoModel

from dwsp_gatefree_train import projected_inputs
from dwsp_locality import CHECKPOINT, DIRECT, NTEST, RUN, SEED, digest, progress
from dwsp_models import MODEL_DIR, cuda_details
from dwsp_pilot import save_json
from dwsp_supervised import NATIVE, native_features

QUESTIONS = [
    "Will this edit make the requested answer win on the original and flip an unseen rephrasing?",
    "Will this edit break at least one previously correct answer about a related subject?",
]
WEIGHTS = CHECKPOINT / "locality_scorer.safetensors"
BOOLQ = Path("data/boolq_validation.parquet")


def cases(kind):
    rows = [json.loads(f.read_text()) for f in sorted(RUN.glob(kind + "_[0-9][0-9][0-9].json"))]
    assert len(rows) == (92 if kind == "dev" else NTEST)
    return rows


def load_model():
    assert cuda_details()["free_mib"] >= 3400
    return AutoModel.from_pretrained(MODEL_DIR / NATIVE["directory"], trust_remote_code=True,
                                     local_files_only=True, use_safetensors=True, dtype=torch.float32,
                                     device_map={"":"cuda:0"}).eval().requires_grad_(False)


def describe(c, option):
    f = option["forecast"]
    correct = [r for r in f if r["margin"] > 0]
    losses = sum(r["margin"] + r["shift"] <= 0 for r in correct)
    weak = sum(r["margin"] + r["shift"] < 1 for r in correct)
    drops = [max(0., -r["shift"]) for r in correct] or [0.]
    overlap = max(r["overlap"] for r in f)
    size = option["strength"] * option["key_norm"] * option["fitted_vector_norm"]
    return (
        f"Qwen change for {c['subject']}: {c['old']} to {c['new']}. Relation {c['relation']}. "
        f"Starting margins for the new answer: {c['before']['rewrite'][0]['margin']:+.1f}, "
        f"{c['before']['seen_paraphrase'][0]['margin']:+.1f}. "
        f"Layer {option['layer']}, {option['position']} position, strength {option['strength']:.2f}, "
        f"weight change norm {size:.2f}. Pre-edit estimates on {len(f)} related prompts: "
        f"{len(correct)} favor the old answer, {losses} predicted reversals, {weak} at risk. "
        f"Mean drop {mean(drops):.2f}, maximum drop {max(drops):.2f}, maximum overlap {overlap:.3f}."
    )


def edits(c):
    return [(i,o) for i,o in enumerate(c["candidates"]) if o["action"] == "edit"]


def raw_logits(scorer, x):
    z = scorer(x).squeeze(-1)
    return (z[...,1] - z[...,0]) / 1.6663223505020142


@torch.no_grad()
def features(model, requests, stage, batch_size=8):
    """Check native yes/no output parity, including reversal of the internal false/true order."""
    # The native model sorts prompts by encoded length inside _run. A scorer
    # hook sees that sorted batch, while the public API returns input order.
    captured = []
    native_run = model._run
    length = sys.modules[model.__class__.__module__]._length
    order = []

    def ordered_run(rows):
        order[:] = sorted(range(len(rows)), key=lambda i: length(rows[i]), reverse=True)
        return native_run(rows)

    model._run = ordered_run
    handle = model.head.scorer.register_forward_pre_hook(lambda m, a: captured.append(a[0].detach().cpu()))
    err = 0.
    out = []
    try:
        for offset in range(0, len(requests), batch_size):
            batch = requests[offset:offset+batch_size]
            captured.clear()
            results = model.system_one_batch([(s, {"q":{"type":"noul","instructions":q}}) for s,q in batch])
            assert len(captured) == 1
            x = captured[0][torch.tensor(order).argsort()]
            ref = torch.tensor([r["answers"]["q"]["noul"] for r in results])
            predicted = raw_logits(model.head.scorer, x.cuda()).sigmoid().cpu()
            err = max(err, float((ref-predicted).abs().max()))
            if err > 5e-5:
                raise ValueError(f"Native probability mismatch {err}")
            out.append(x)
            if offset % 160 == 0 or offset+len(batch) == len(requests):
                progress(stage, completed=offset+len(batch), total=len(requests), max_parity_error=err,
                         peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    finally:
        handle.remove()
        del model._run
    return torch.cat(out)


def task_features(model, records, stage):
    items = [(describe(c,o), q) for c in records for _,o in edits(c) for q in QUESTIONS]
    return features(model, items, stage).reshape(len(records),6,2,2,-1)


def labels(records):
    return torch.tensor([[[bool(o["metrics"]["rewrite"] and o["metrics"]["blind_paraphrase_flips"]),
                           o["metrics"]["blind_neighbors_lost"] > 0] for _,o in edits(c)] for c in records],
                        dtype=torch.float32)


def utility(p):
    return p[...,0] * (1-p[...,1])


def fit():
    records = cases("dev")
    torch.manual_seed(SEED)
    model = load_model()
    x = task_features(model, records, "encoding")
    y = labels(records)
    scorer = model.head.scorer.requires_grad_(True)
    dev = [i for i,c in enumerate(records) if c["split"] == "validation"]
    tr = [i for i,c in enumerate(records) if c["split"] != "validation"]
    assert (len(tr),len(dev)) == (80,12)
    initial = {k:t.detach().cpu().clone() for k,t in scorer.state_dict().items()}
    history = []
    winner = best = None
    for rate in (0.00005,0.0002):
        torch.manual_seed(SEED)
        scorer.load_state_dict(initial)
        opt = torch.optim.AdamW(scorer.parameters(), lr=rate)
        for epoch in range(1,25):
            scorer.train()
            for subset in torch.randperm(len(tr)).split(8):
                idx = [tr[i] for i in subset.tolist()]
                logits = raw_logits(scorer,x[idx].cuda())
                loss = F.binary_cross_entropy_with_logits(logits,y[idx].cuda())
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.)
                opt.step()
            scorer.eval()
            with torch.no_grad():
                p = raw_logits(scorer,x[dev].cuda()).sigmoid().cpu()
            brier = ((p-y[dev])**2).mean((0,1))
            u, options = utility(p).max(dim=1)
            chosen = y[dev][torch.arange(len(dev)),options]
            top = chosen[u.argsort(descending=True)[:len(dev)//2]]
            wins = int((top[:,0]*(1-top[:,1])).sum())
            harm = int(top[:,1].sum())
            row = dict(learning_rate=rate,epoch=epoch,brier=brier.tolist(),wins=wins,harm=harm,
                       threshold=float(u.median()))
            history.append(row)
            key = (wins-harm, -float(brier.sum()),wins)
            if best is None or key > best:
                best = key
                state = {k:v.detach().cpu().clone() for k,v in scorer.state_dict().items()}
                winner = row
    CHECKPOINT.mkdir(parents=True, exist_ok=True)
    save_file(state,str(WEIGHTS),metadata={"base":NATIVE["repo"],"revision":NATIVE["revision"],"part":"head.scorer"})
    meta = {"winner":winner, "history":history, "train":len(tr),"validation":len(dev),
            "train_label_rates":y[tr].mean((0,1)).tolist(),"checkpoint":str(WEIGHTS),"sha256":digest(WEIGHTS),
            "criterion":"top-half strict minus harmful count, then combined Brier loss",
            "questions":QUESTIONS,"seed":SEED,"parameters":sum(p.numel() for p in scorer.parameters())}
    save_json(RUN/"training.json",meta)
    progress("trained",winner=winner)


def previous():
    rows = cases("test")
    spec = json.loads((DIRECT/"locked_checkpoints.json").read_text())["projected"]
    assert digest(Path(spec["checkpoint"])) == spec["sha256"]
    scorer, x, _, meta = native_features(rows, MODEL_DIR, RUN, render=projected_inputs)
    scorer.load_state_dict(load_file(spec["checkpoint"]))
    # Only the edit mask is needed for inference. No test outcome labels exist at this point.
    with torch.no_grad():
        from dwsp_gatefree_train import edit_readout
        mask = torch.tensor([[o["action"] == "edit" for o in c["candidates"]] for c in rows])
        logits = torch.cat([scorer(b.cuda()).squeeze(-1).cpu() for b in x.split(8)])
        from dwsp_supervised import TEMPERATURE
        margin, scores = edit_readout(logits/TEMPERATURE,mask[:,None,:])
        ranked = scores.softmax(-1).mean(dim=1)
    save_json(RUN/"prior.json", {"metadata":meta, "cutoff":spec["cutoff"],
             "predictions":[{"id":c["case_id"],"score":float(s),"choice":int(v.argmax()),"ranking":v.tolist()}
                            for c,s,v in zip(rows,margin.mean(dim=1),ranked,strict=True)]})
    progress("prior_complete",subjects=len(rows))


def load_fitted(model):
    meta = json.loads((RUN/"training.json").read_text())
    assert digest(WEIGHTS) == meta["sha256"]
    model.head.scorer.load_state_dict(load_file(str(WEIGHTS)))
    return meta


def decide():
    rows = cases("test")
    assert not any("metrics" in o or "scores" in o for c in rows for o in c["candidates"])
    model = load_model()
    x = task_features(model, rows, "deciding")
    meta = load_fitted(model)
    scores = raw_logits(model.head.scorer, x.cuda()).sigmoid().cpu()
    prior = json.loads((RUN/"prior.json").read_text())
    decisions = []
    for c,p,old in zip(rows,scores,prior["predictions"],strict=True):
        assert c["case_id"] == old["id"]
        predicted = [{"choice":i,"benefit":float(pair[0]),"risk":float(pair[1]), "score":float(utility(pair)),
                      "input":describe(c,o)} for (i,o),pair in zip(edits(c),p,strict=True)]
        best = max(predicted,key=lambda r:r["score"])
        decisions.append({"case_id":c["case_id"], "subject":c["subject"],"forecasts":predicted,
                          "skip":next(i for i,o in enumerate(c["candidates"]) if o["action"]=="none"),
                          "factor_hash":digest(RUN/c["factor_file"]),"previous":old,
                          "locality":{"score":best["score"],"choice":best["choice"]}})
    for name, threshold in (("previous",prior["cutoff"]),("locality",meta["winner"]["threshold"])):
        for rank, row in enumerate(sorted(decisions,key=lambda r:-r[name]["score"]),1):
            d = row[name]
            d.update(rank=rank, natural=d["choice"] if d["score"]>threshold else row["skip"],
                     matched=d["choice"] if rank <= NTEST//2 else row["skip"])
    save_json(RUN/"decisions.json", decisions)
    save_json(RUN/"locked.json",{"decisions":digest(RUN/"decisions.json"),"model":meta["sha256"],
                                "test_files":[digest(p) for p in sorted(RUN.glob("test_[0-9]*.json"))]})
    progress("locked_decisions",count=len(rows))


def boolq():
    sys.path.insert(0,".cache/boolq-reader")
    import duckdb
    rows = duckdb.sql("SELECT passage, question, answer FROM 'data/boolq_validation.parquet'").fetchall()
    assert len(rows)==3270
    model = load_model()
    ordered = sorted(range(len(rows)),key=lambda i:len(rows[i][0]))
    requests = [(rows[i][0], rows[i][1].rstrip("?")+"?") for i in ordered]
    x = features(model,requests,"boolq",batch_size=6)
    gold = torch.tensor([rows[i][2] for i in ordered])
    result = {"n":len(rows),"source_sha256":digest(BOOLQ),"input":"passage as state, question as yes/no instruction",
              "row_indices":ordered,"answers":gold.tolist()}
    for name in ("base","previous","locality"):
        if name == "previous":
            spec = json.loads((DIRECT/"locked_checkpoints.json").read_text())["projected"]
            model.head.scorer.load_state_dict(load_file(spec["checkpoint"]))
        elif name == "locality":
            load_fitted(model)
        p = torch.cat([raw_logits(model.head.scorer,b.cuda()).sigmoid().cpu() for b in x.split(64)])
        right = int(((p>=0.5)==gold).sum())
        result[name] = {"correct":right,"accuracy":right/len(rows),"yes":p.tolist()}
    save_json(RUN/"boolq.json",result)
    progress("boolq_finished",correct={k:result[k]["correct"] for k in ("base","previous","locality")})


if __name__ == "__main__":
    {"train":fit,"previous":previous,"decide":decide,"boolq":boolq}[sys.argv[1]]()

