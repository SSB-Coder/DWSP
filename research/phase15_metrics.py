"""Calculate paired and independent benchmark statistics from locked predictions."""
from statistics import mean
import numpy as np

from phase15_data import ROOT, SEED, SIZES, read, rows
from phase15_eval import locked, selected
from phase15_train import VERSIONS
from dwsp_pilot import save_json

N=SIZES["test"]
DRAWS=np.random.default_rng(SEED).integers(0,N,(5000,N))
COUNTS=np.array([np.bincount(x,minlength=N) for x in DRAWS],dtype=float)


def cluster_auc(probability,label):
    p=np.asarray(probability).ravel()
    y=np.asarray(label,dtype=float).ravel()
    pairwise=((p[:,None]>p)+0.5*(p[:,None]==p))*y[:,None]*(1.-y)
    by_case=pairwise.reshape(N,6,N,6).sum(axis=(1,3))
    pos=COUNTS@y.reshape(N,6).sum(axis=1)
    denom=pos*(len(p)-pos)
    totals=((COUNTS@by_case)*COUNTS).sum(axis=1)
    limits=np.percentile(totals[denom>0]/denom[denom>0],[2.5,97.5]).tolist()
    return {"auc":float(pairwise.sum()/(y.sum()*(len(y)-y.sum()))),"ci":limits,
            "brier":float(((y-p)**2).mean()),"positives":int(y.sum()),"n":len(y)}


def summarise(actions):
    metrics=[o["metrics"] for o in actions]
    n=sum(o["action"]=="edit" for o in actions)
    strict=sum(m["strict_new_fact"] for m in metrics)
    harmful=sum(m["blind_neighbors_lost"]>0 for m in metrics)
    rate=lambda key:mean(float(m[key]) for m in metrics)
    full_paraphrase=mean(x["correct"] for o in actions for g in ("seen_paraphrase","blind_paraphrases") for x in o["scores"][g])
    full_neighbors=mean(x["correct"] for o in actions for g in ("seen_neighbors","blind_neighbors") for x in o["scores"][g])
    parts=[rate("rewrite"),full_paraphrase,full_neighbors]
    return dict(edits=n,strict=strict,joint=sum(m["joint_success"] for m in metrics),
                harmful=harmful,lost=sum(m["blind_neighbors_lost"] for m in metrics),
                strict_rate=strict/n if n else None,harm_rate=harmful/n if n else None,
                rewrite=rate("rewrite"),hidden_rephrase=rate("blind_paraphrase"),
                locality=rate("blind_neighborhood_score"),cfplus=rate("counterfact_plus_score"),
                kl=mean(mean(m["counterfact_plus_kl"]) for m in metrics),
                all_paraphrase=full_paraphrase,all_neighbors=full_neighbors,
                harmonic=3/sum(1/x for x in parts) if min(parts)>0 else 0.)


def raw_outcome(o):
    m=o["metrics"]
    return [int(m["strict_new_fact"]),int(m["blind_neighbors_lost"]>0),m["blind_neighbors_lost"]]


def measure():
    cases,decisions=locked("test")
    outcomes=[read(ROOT/"outcomes"/f"{i:04}.json") for i in range(N)]
    verified=0
    drift=0.
    for i,(r,d) in enumerate(zip(outcomes,decisions,strict=True)):
        assert r["case_id"]==d["id"]
        replay=read(ROOT/"replay"/f"{i:04}.json")
        assert replay["id"]==d["id"] and [a["choice"] for a in replay["checks"]]==selected(d)
        for item in replay["checks"]:
            verified+=1
            drift=max(drift,item["margin_drift"])
            assert item["metrics"]["strict_new_fact"]==r["candidates"][item["choice"]]["metrics"]["strict_new_fact"]
    assert (ROOT/"locked.json").stat().st_mtime <= min(f.stat().st_mtime for f in (ROOT/"outcomes").glob("*.json"))
    baseline=[r["candidates"][d["skip"]] for r,d in zip(outcomes,decisions,strict=True)]
    result={"unedited":summarise(baseline),"distinct_replayed":verified,"max_drift":drift,
            "strict_possible":sum(any(o["metrics"]["strict_new_fact"] for o in r["candidates"]) for r in outcomes),
            "policies":{}}
    for name in VERSIONS:
        stats={}
        for mode in ("natural","matched"):
            actions=[r["candidates"][d[name][mode]] for r,d in zip(outcomes,decisions,strict=True)]
            stats[mode]=summarise(actions)
        assert stats["matched"]["edits"]==N//2
        p,y=[],[]
        for c,d in zip(outcomes,decisions,strict=True):
            for x,probs in zip(d["inputs"],d[name]["probabilities"],strict=True):
                m=c["candidates"][x["index"]]["metrics"]
                p.append(probs)
                y.append([m["rewrite"] and m["blind_paraphrase"],m["blind_neighbors_lost"]>0,
                          m["rewrite"],m["blind_paraphrase"],m["blind_neighbors_lost"]/8])
        for idx,key in enumerate(("benefit","risk","rewrite","paraphrase")[:len(p[0])]):
            stats[key]=cluster_auc(np.array(p)[:,idx],np.array(y)[:,idx])
        if len(p[0])==5:
            stats["severity_mae"]=float(8*np.mean(np.abs(np.array(p)[:,4]-np.array(y)[:,4])))
        details=np.array([raw_outcome(c["candidates"][d[name]["choice"]]) for c,d in zip(outcomes,decisions,strict=True)])
        ranks=np.array([d[name]["rank"] for d in decisions])
        stats["curve"]=np.cumsum(details[ranks.argsort()],axis=0).tolist()
        keep=np.argsort(ranks[DRAWS],axis=1)[:,:N//2]
        draws=details[np.take_along_axis(DRAWS,keep,axis=1)].sum(axis=1)
        if name=="A":
            baseline_draws=draws
        stats["diff_vs_A_95"]=np.percentile(draws-baseline_draws,[2.5,97.5],axis=0).T.tolist()
        stats["same_A_subjects"]=summarise([c["candidates"][d[name]["choice"] if d["A"]["rank"]<=100 else d["skip"]]
                                             for c,d in zip(outcomes,decisions,strict=True)])
        result["policies"][name]=stats
    return result


def transfer_results():
    _,decisions=locked("zs")
    results=read(ROOT/"zs_outcomes.json")
    out={}
    for name in ("original",*VERSIONS):
        out[name]={}
        for mode in ("matched","natural"):
            stats=[]
            for r,d in zip(results,decisions,strict=True):
                assert r["id"]==d["id"]
                a=r["before"]
                b=r["choices"][str(d[name][mode])] if name!="original" else a
                lost=sum(x and not y for x,y in zip(a["locality"],b["locality"],strict=True))
                strict=all(b["rewrite"]) and all(b["rephrase"]) and not all(a["rephrase"]) and lost==0
                stats.append([mean(b["rewrite"]),mean(b["rephrase"]),mean(b["locality"]),int(strict),lost])
            out[name][mode]=dict(zip(("rewrite","rephrase","locality","strict","lost_tokens"),
                                             [*np.mean(stats,axis=0)[:3].tolist(),*np.sum(stats,axis=0)[3:].astype(int).tolist()]))
    return out


def general():
    b=read(ROOT/"boolq.json")
    q=read(ROOT/"mmlu.json")
    assert sorted(b["ids"])==list(range(3270)) and len(set(q["ids"]))==140
    answers=np.array(q["gold"])
    original=np.array(q["baseline"])==answers
    out={"qwen":float(original.mean()), "base_d1":b["scores"]["base"]["right"]/3270}
    for name in VERSIONS:
        right=b["scores"][name]["right"]
        assert right==sum((p>=0.5)==y for p,y in zip(b["scores"][name]["yes"],b["gold"],strict=True))
        scores=np.array([r["predicted"] for r in q["results"] if name in r["policies"]])==answers
        assert scores.shape==(10,140)
        out[name]=dict(boolq=right/3270,mmlu=float(scores.mean()),lost=int((original & ~scores).sum()),
                       gained=int((~original & scores).sum()))
    return out


if __name__=="__main__":
    save_json(ROOT/"metrics.json",measure())

