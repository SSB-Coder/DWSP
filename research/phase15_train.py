"""Train native d1-Omni scorers using frozen, parity-checked System One representations."""
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

import dwsp_locality_train as native
from dwsp_locality_train import describe, edits, features, load_model, raw_logits
from dwsp_locality import digest
from dwsp_cf_experiment import subject_key
from dwsp_pilot import save_json
from phase15_data import ROOT, MODELS, OLD, SEEDS, read, rows, progress

native.progress = progress
VERSIONS = ("A","A_refit","B","C","D")
QUESTIONS = [
    "Will the requested answer win on the original wording and on another wording after this change?",
    native.QUESTIONS[1],
    "Will Qwen prefer the requested answer on the original wording?",
    "Will Qwen prefer the requested answer on a new wording?",
    "What fraction of the eight related prompts will lose a previously correct answer? Estimate the probability for one prompt.",
]
TASKS = {"A":native.QUESTIONS, "A_refit":native.QUESTIONS,"B":QUESTIONS[:2],"C":QUESTIONS,"D":QUESTIONS}


def enriched(c,o):
    parts = [describe(c,o)]
    for i,m in enumerate(o["target_estimates"]):
        after = m["baseline"]+m["gain"]
        result = "win" if after>0 else "loss"
        parts.append(f"Source wording {i+1}: predicted {result}, margin {after:+.1f}, "
                     f"gain {m['gain']:+.1f}, activation coupling {m['gate']:.2f}.")
    return " ".join(parts)


def requests(records,version):
    render = describe if version in ("A","A_refit") else enriched
    return [(render(c,o),q) for c in records for _,o in edits(c) for q in TASKS[version]]


def encode(model,records,kind,version):
    texts = requests(records,version)
    blocks = []
    for start in range(0,len(texts),960):
        blocks.append(features(model,texts[start:start+960],f"{kind}_{version}_features",batch_size=12))
        progress(f"{kind}_{version}_encoding",completed=min(len(texts),start+960),total=len(texts))
    return torch.cat(blocks).reshape(len(records),6,len(TASKS[version]),2,-1)


def target(records):
    labels=[]
    for case in records:
        subject=[]
        for _,o in edits(case):
            m=o["metrics"]
            subject.append([m["rewrite"] and m["blind_paraphrase"],m["blind_neighbors_lost"]>0,
                            m["rewrite"],m["blind_paraphrase"],m["blind_neighbors_lost"]/8,
                            m["strict_new_fact"],bool(m["rewrite"] and m["blind_paraphrase_flips"])])
        labels.append(subject)
    return torch.tensor(labels,dtype=torch.float32)


def value(p):
    if p.shape[-1]==2:
        return p[...,0]*(1-p[...,1])
    benefit = (p[...,0]+p[...,2]*p[...,3])/2
    return benefit*(1-p[...,1])-0.5*p[...,4]


def objective(logits,y,version):
    gold=y[...,:logits.size(-1)].clone()
    if version=="A_refit":
        gold[...,0]=y[...,6]
    loss=F.binary_cross_entropy_with_logits(logits,gold)
    if version=="D":
        # Prefer a successful localized edit, then fewer regressions, within the same subject.
        merit=2*y[...,0]*(1-y[...,1])+0.5*y[...,0]-y[...,1]-y[...,4]
        better=merit.unsqueeze(2)>merit.unsqueeze(1)
        scores=value(logits.sigmoid())
        difference=scores.unsqueeze(2)-scores.unsqueeze(1)
        pairs=(F.softplus(-4*difference)*better).sum()/better.sum().clamp_min(1)
        loss=loss+0.4*pairs
    return loss


@torch.no_grad()
def predict(scorer,x):
    scorer.eval()
    return torch.cat([raw_logits(scorer,b.cuda()).sigmoid().cpu() for b in x.split(8)])


def validation(p,y):
    scores,options=value(p).max(dim=1)
    top=scores.argsort(descending=True)[:len(y)//2]
    chosen=y[top,options[top]]
    strict=int(chosen[:,5].sum())
    harm=int(chosen[:,1].sum())
    lost=int(8*chosen[:,4].sum())
    return dict(strict=strict,harm=harm,lost=lost,cutoff=float(scores.median()))


def fit(scorer,initial,x,y,version,seed):
    torch.manual_seed(seed)
    scorer.load_state_dict(initial)
    scorer.requires_grad_(True)
    optimizer=torch.optim.AdamW(scorer.parameters(),lr=0.0001,weight_decay=0.01)
    best=None
    history=[]
    for epoch in range(1,21):
        scorer.train()
        total=0.
        for ids in torch.randperm(400).split(8):
            logits=raw_logits(scorer,x[ids].cuda())
            loss=objective(logits,y[ids].cuda(),version)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(),1.)
            optimizer.step()
            total+=float(loss.detach())
        probs=predict(scorer,x[400:])
        val=validation(probs,y[400:])
        val_loss=float(objective(torch.logit(probs.clamp(1e-6,1-1e-6)),y[400:],version))
        row=dict(epoch=epoch,seed=seed,loss=total/50,val_loss=val_loss,**val)
        history.append(row)
        key=(val["strict"]-val["harm"],-val["lost"],-val_loss)
        if best is None or key>best:
            best=key
            best_row=row
            weights={k:v.detach().cpu().clone() for k,v in scorer.state_dict().items()}
    filename=MODELS/f"{version}_{seed}.safetensors"
    save_file(weights,str(filename),metadata={"base":native.NATIVE["repo"],"revision":native.NATIVE["revision"],"part":"head.scorer"})
    return dict(best=best_row,history=history,weights=str(filename),sha256=digest(filename),key=best)


def training():
    MODELS.mkdir(parents=True,exist_ok=True)
    dataset=rows("train")+rows("val")
    assert len({subject_key(c["subject"]) for c in dataset})==480
    y=target(dataset)
    model=load_model()
    scorer=model.head.scorer
    initial={k:v.detach().cpu().clone() for k,v in scorer.state_dict().items()}
    frozen=read(OLD/"training.json")
    assert digest(native.WEIGHTS)==frozen["sha256"]
    winners={"A":{"weights":str(native.WEIGHTS),"sha256":frozen["sha256"],"best":frozen["winner"]}}
    for fmt,versions in (("A",["A_refit"]),("C",["B","C","D"])):
        scorer.load_state_dict(initial)
        x=encode(model,dataset,"dev",fmt)
        for version in versions:
            inputs=x[:,:,:len(TASKS[version])]
            trials=[]
            for seed in SEEDS:
                record=ROOT/f"fit_{version}_{seed}.json"
                if not record.exists():
                    save_json(record,fit(scorer,initial,inputs,y,version,seed))
                trial=read(record)
                trials.append(trial)
                progress("training",version=version,seed=seed,validation=trial["best"])
            winner=max(trials,key=lambda t:t["key"])
            winners[version]={k:winner[k] for k in ("weights","sha256","best")}
    save_json(ROOT/"checkpoints.json",winners)


def decisions():
    winners=read(ROOT/"checkpoints.json")
    model=load_model()
    scorer=model.head.scorer
    initial={k:v.detach().cpu().clone() for k,v in scorer.state_dict().items()}
    seen={subject_key(c["subject"]) for s in ("train","val") for c in rows(s)}
    for kind in ("test","zs"):
        samples=rows(kind)
        assert len(seen|{subject_key(c["subject"]) for c in samples})==len(seen)+len(samples)
        seen.update(subject_key(c["subject"]) for c in samples)
        assert not any("scores" in o or "metrics" in o for c in samples for o in c["candidates"])
        trace=[]
        for c in samples:
            trace.append({"id":c["case_id"],"subject":c["subject"],"factor_sha256":digest(ROOT/c["factor_file"]),
                          "skip":next(j for j,o in enumerate(c["candidates"]) if o["action"]=="none"),
                          "inputs":[dict(index=i,layer=o["layer"],strength=o["strength"],text=enriched(c,o)) for i,o in edits(c)]})
        for fmt,versions in (("A",["A","A_refit"]),("C",["B","C","D"])):
            scorer.load_state_dict(initial)
            x=encode(model,samples,kind,fmt)
            for version in versions:
                spec=winners[version]
                path=Path(spec["weights"])
                assert digest(path)==spec["sha256"]
                scorer.load_state_dict(load_file(str(path)))
                probs=predict(scorer,x[:,:,:len(TASKS[version])])
                scores=value(probs)
                for d,p,s in zip(trace,probs,scores,strict=True):
                    best=int(s.argmax())
                    idx=d["inputs"][best]["index"]
                    d[version]={"choice":idx,"probabilities":p.tolist(),"scores":s.tolist(),
                                "confidence":float(s[best]),"natural":idx if float(s[best])>spec["best"].get("cutoff",spec["best"].get("threshold")) else d["skip"]}
                order=sorted(trace,key=lambda d:-d[version]["confidence"])
                for rank,d in enumerate(order,1):
                    decision=d[version]
                    decision["rank"]=rank
                    decision["matched"]=decision["choice"] if rank<=len(trace)//2 else d["skip"]
        path=ROOT/f"{kind}_decisions.json"
        save_json(path,trace)
    manifest={str(f):digest(f) for f in [ROOT/"checkpoints.json",ROOT/"protocol.json",ROOT/"test_decisions.json",
             ROOT/"zs_decisions.json",*sorted((ROOT/"test").glob("*.json")),*sorted((ROOT/"zs").glob("*.json"))]}
    save_json(ROOT/"locked.json",manifest)
    progress("locked",subjects=len(seen))


if __name__=="__main__":
    {"train":training,"decide":decisions}[sys.argv[1]]()

