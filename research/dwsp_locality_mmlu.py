"""Paired zero-shot, answer-letter MMLU-Pro check on Qwen3.5-2B-Base."""
from collections import defaultdict
from pathlib import Path
import random
import sys

from safetensors.torch import load_file
import torch

from dwsp_cf_editor import applied_edit
from dwsp_collect import fit_check
from dwsp_locality import RUN, SEED, digest, progress
from dwsp_locality_eval import read_lock, POLICIES
from dwsp_models import GPUModels
from dwsp_pilot import save_json

DATA = Path("data/mmlu_pro_test.parquet")


def sample():
    sys.path.insert(0,".cache/boolq-reader")
    import duckdb
    assert digest(DATA) == "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
    pool = defaultdict(list)
    for ident, subject, question, options, answer in duckdb.sql(
        "SELECT question_id, category, question, options, answer_index "
        "FROM 'data/mmlu_pro_test.parquet' ORDER BY question_id"
    ).fetchall():
        choices = "\n".join(f"{chr(65+i)}. {s}" for i,s in enumerate(options))
        pool[subject].append({"id":ident,"subject":subject,"gold":answer,"n":len(options),
                              "text":f"Question: {question}\n{choices}\nAnswer:"})
    rng = random.Random(SEED)
    assert len(pool)==14
    return [item for k in sorted(pool) for item in rng.sample(pool[k],10)]


@torch.no_grad()
def score(model, batches, letters):
    predictions = []
    for ids, mask, counts in batches:
        logits = model(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=1).logits[:,0,letters]
        predictions.extend(int(x[:n].argmax()) for x,n in zip(logits,counts,strict=True))
    return predictions


def prepare(tok, items):
    keys = [tok.encode(" "+chr(65+i),add_special_tokens=False) for i in range(10)]
    assert all(len(key)==1 for key in keys)
    tok.padding_side = "left"
    items.sort(key=lambda q:len(tok.encode(q["text"],add_special_tokens=False)))
    batches = []
    start = 0
    while start < len(items):
        stop = start+1
        while stop < min(len(items),start+6) and (stop+1-start)*len(tok.encode(items[stop]["text"])) <= 1200:
            stop += 1
        sub = items[start:stop]
        encoded = tok([row["text"] for row in sub],add_special_tokens=False,return_tensors="pt",padding=True)
        batches.append((encoded.input_ids.cuda(),encoded.attention_mask.cuda(),[row["n"] for row in sub]))
        start = stop
    return batches, [x[0] for x in keys]


def run():
    fit_check()
    records, decisions = read_lock()
    items = sample()
    with GPUModels(controller=False) as models:
        model = models.activate("target")
        batches, letters = prepare(models._tokenizer,items)
        baseline = score(model,batches,letters)
        gold = [r["gold"] for r in items]
        chosen = []
        for c,d in zip(records,decisions,strict=True):
            picks = {p:d[p]["matched"] for p in POLICIES}
            for index in sorted(set(picks.values()) - {d["skip"]}):
                chosen.append((c,index,[p for p,i in picks.items() if i==index]))
        rows = []
        for c,index,policies in chosen:
            factor = load_file(str(RUN/c["factor_file"]),device="cuda")
            o = c["candidates"][index]
            name = o["factor_id"]
            edit = dict(layer=o["layer"],key=factor[name+".key"],vector=factor[name+".vector"])
            with applied_edit(models,edit,o["strength"]):
                pred = score(model,batches,letters)
            rows.append({"case_id":c["case_id"],"choice":index,"policies":policies,"predicted":pred,
                         "correct":sum(a==b for a,b in zip(pred,gold,strict=True)),
                         "lost":sum(a!=b and b==y for a,b,y in zip(pred,baseline,gold,strict=True)),
                         "gained":sum(a!=b and a==y for a,b,y in zip(pred,baseline,gold,strict=True))})
            progress("mmlu",count=len(rows),total=len(chosen),peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
        assert baseline == score(model,batches,letters)
    stats = {}
    for p in POLICIES:
        group = [r for r in rows if p in r["policies"]]
        assert len(group)==24
        stats[p] = {k:sum(r[k] for r in group) for k in ("correct","lost","gained")}
    save_json(RUN/"mmlu.json",{"source_sha256":digest(DATA),"method":"zero-shot letter likelihood, 10 per category",
              "seed":SEED,"n":len(items),"ids":[r["id"] for r in items],"gold":gold,"original":baseline,
              "original_correct":sum(a==b for a,b in zip(baseline,gold,strict=True)),"stats":stats,"rows":rows})


if __name__ == "__main__":
    run()

