"""Detached V18 replay and two locked sequence-level comparisons."""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from benchmarks.matched_score import METRICS,digest,paired,read


def exact(x,y):
    """Return the first unequal frame, comparing raw bytes including signed zeros."""
    if x.dtype!=y.dtype or x.shape!=y.shape or not x.size:
        raise ValueError("changed array schema")
    def raw(a):
        return np.ascontiguousarray(a).view(np.uint8).reshape(len(a),-1)
    ids = np.flatnonzero(np.any(raw(x)!=raw(y),axis=1))
    return int(ids[0]) if len(ids) else None


def match(left,right,names):
    a,b = [read(p/"run.json") for p in (left,right)]
    if (a["method"],a["key"],b["method"],b["key"])!=("complete",0,"complete_xor",2486):
        raise ValueError("unmatched order conditions")
    if any(a[k]!=b[k] for k in (set(a)|set(b))-{"method","key"}):
        raise ValueError("configuration difference")
    first = {}
    for name in names:
        for mode in ("causal","provided"):
            stem = name+"__"+mode
            r,s = [read(p/(stem+".json")) for p in (left,right)]
            if (any(r[k]!=s[k] for k in ("inputs","expected","objects","mode","name","N"))
                        or (not a["smoke"] and r["inputs"]!=r["expected"])):
                raise ValueError("changed input")
            x,y = [p/(stem+".npz") for p in (left,right)]
            if digest(x)!=r["archive"] or digest(y)!=s["archive"]:
                raise ValueError("archive substitution")
            with np.load(x,allow_pickle=False) as p,np.load(y,allow_pickle=False) as q:
                if p["poses"].shape!=(r["N"],len(r["objects"]),4,4):
                    raise ValueError("invalid pose shape")
                first[stem] = {k:exact(p[k],q[k]) for k in ("poses","events","counts")}
                first[stem].update(base=r["archive"],xor=s["archive"],inputs=r["inputs"])
    return first


def evaluate(records,first):
    all_scores = {k:read(records/(k+".json")) for k in ("complete","surfel","p2p")}
    ref = all_scores["complete"]
    for method,d in all_scores.items():
        if (d["names"]!=ref["names"] or d["eval"]!=ref["eval"] or d["run"]["smoke"]
                or d["run"]["generator"]!=ref["run"]["generator"]
                or d["run"]["method"]!=method or d["run"]["seed"]!=7119):
            raise ValueError("different scorer, generator or tracker")
    if len(ref["names"])!=11:
        raise ValueError("incomplete suite")
    result = {}
    for mode in ("causal","provided"):
        same = {}
        per,instances,fail = {},{},{}
        for method,d in all_scores.items():
            rows = []
            for name in d["names"]:
                stem = name+"__"+mode
                r = d["rows"][stem+"__"+method]
                ids = [(o["instance"],o["N"],o["vertices"]) for o in r["objects"]]
                if (same.setdefault(stem,ids)!=ids or first[stem]["inputs"]!=r["inputs"]
                        or method=="complete" and first[stem]["base"]!=r["pred"]):
                    raise ValueError("unpaired scene or mesh")
                rows.append(r)
            objs = [o for r in rows for o in r["objects"]]
            if len(objs)!=19:
                raise ValueError("incomplete object set")
            per[method] = {k:np.asarray([np.mean([v[k] for v in r["objects"]]) for r in rows])
                           for k in METRICS}
            instances[method] = {k:float(np.mean([o[k] for o in objs])) for k in METRICS}
            fail[method] = int(sum(o["missed"] for o in objs))
        gaps = {}
        for k in ("surfel","p2p"):
            gaps[k] = {m:paired(per["complete"][m]-per[k][m]) for m in METRICS}
        result[mode] = dict(missed=fail,instance=instances,
                            mean={k:{m:float(scores.mean()) for m,scores in v.items()} for k,v in per.items()},
                            per_sequence={k:{m:scores.tolist() for m,scores in v.items()} for k,v in per.items()},
                            complete_minus=gaps)
    comparisons = result["causal"]["complete_minus"]
    bound = 0.
    for i,k in enumerate(sorted(comparisons,key=lambda k:comparisons[k]["adds"]["p"])):
        test = comparisons[k]["adds"]
        bound = max(bound,min(1.,test["p"]*(2-i)))
        test.update(holm=bound,positive_claim=bool(bound<.05 and test["ci"][0]>0.))
    return dict(names=ref["names"],eval=ref["eval"],results=result,
                scores={k:digest(records/(k+".json")) for k in all_scores})


if __name__=="__main__":
    p = ArgumentParser()
    for k in ("left","right","scores","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    names = read(a.scores/"complete.json")["names"]
    audit = match(a.left,a.right,names)
    summary = evaluate(a.scores,audit)
    summary.update(replay=audit,exact={k:sum(r[k] is None for r in audit.values())
                                       for k in ("poses","events","counts")})
    body = json.dumps(summary,sort_keys=True,separators=(",",":"),allow_nan=False)
    if not a.out.exists():
        a.out.write_text(body)
    if a.out.read_text()!=body:
        raise ValueError("changed summary")
    print(summary["exact"])
    for mode,v in summary["results"].items():
        for k,x in v["mean"].items():
            print(mode,k,x["adds"],x["add"],x["pose5"])
        print(v["complete_minus"]["p2p"]["adds"])
