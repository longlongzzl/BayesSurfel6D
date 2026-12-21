"""Paired first-divergence accounting. Device fingerprints are diagnostic only."""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from benchmarks import trace_trials as t,tile_report as tr
from benchmarks.tile_report import insist


def check_root(path,prefix):
    cfg = json.loads((path/"run.json").read_bytes())
    hashes = dict(tiles=t.tiles,complete=t.complete,integral=t.integral,original=t.original,
                  capacity=t.capacity,driver=t,policy=t.paired)
    for k,m in hashes.items():
        insist(cfg[k]==t.digest(m.__file__),f"changed {k}")
    insist(cfg["protocol"]==t.digest(Path(__file__).with_name("TRACE_PROTOCOL.md")),"protocol")
    insist(cfg["hashes"]==t.suite.code_hashes() and cfg["seed"]==t.SEED,"wrong model")
    insist(cfg["methods"]==list(t.METHODS) and cfg["policies"]==["native"] and cfg["names"]==t.PANEL,
           "expected the four matched methods on both scenes")
    if not prefix:
        insist(cfg["repeats"]==3 and cfg["limit"]==0,"missing repeated full trajectories")
    return cfg


def validate(data):
    v,b = data["signatures"],data["offsets"]
    n = len(data["ids"])
    insist(v.ndim==2 and v.shape[1]==20 and v.dtype==np.int32 and not v[:,3].any(),"signature")
    insist(b.shape==(n+1,) and b[0]==0 and np.all(np.diff(b)>=0) and b[-1]==len(v),"index")
    s = np.cumsum(np.r_[np.zeros((1,2),np.int64),v[:,:2]],axis=0)[b[1:]]
    insist(np.array_equal(s,data["counts"][:,:,2:4].sum(1)),"incidence")
    insist(not (v[:,:3]<0).any() and v[:,2].max()<=4096,"capacity")
    first = np.flatnonzero(v[:,0])
    return dict(first_spill=spot(data,int(first[0])) if len(first) else None,
                launches=len(v),max_occupancy=int(v[:,2].max()),spill=int(v[:,0].sum()),
                excess=int(v[:,1].sum()),signature=sha256(v.tobytes()).hexdigest())


def spot(x,j):
    f = np.searchsorted(x["offsets"],j,side="right")-1
    return [int(x["ids"][f]),int(j-x["offsets"][f])]


def compare(a,b):
    tr.ensure_pair(a,b)
    # Only compare matching launches. Stop at the first differing count.
    first = np.flatnonzero(np.diff(a["offsets"])!=np.diff(b["offsets"]))
    j = int(first[0]) if len(first) else len(a["ids"])
    end = int(min(a["offsets"][min(len(a["ids"]),j+1)],b["offsets"][min(len(a["ids"]),j+1)]))
    v = a["signatures"][:end]!=b["signatures"][:end]
    times = dict(schedule=int(a["ids"][j]) if len(first) else None)
    for i,s in enumerate(t.capacity.SUMMARY[4:]):
        f = np.flatnonzero(v[:,4+2*i:6+2*i].any(1))
        times[s] = spot(a,int(f[0])) if len(f) else None
    for k in ("events","poses","counts"):
        l,r = a[k],b[k]
        # Signed zero matters here.
        diff = l.reshape(len(l),-1).copy().view(np.uint8)!=r.reshape(len(r),-1).copy().view(np.uint8)
        times[k+"_bytes"] = tr.first(a["ids"],diff.any(axis=1))
    return times


def inspect(root,name,cfg,prefix):
    seq = t.get_scene(name)[0]
    runs,meta,cache = {},{},{}
    first = None
    for m in t.METHODS:
        for rep in range(cfg["repeats"]):
            k = f"{m}_{rep}"
            q = tr.load(root,name,m,rep)
            if first is None:
                first = q
                gt = list(tr.evaluation(seq,q,partial=prefix))
            tr.ensure_pair(first,q)
            info = validate(q)
            y = tr.score(q,gt,cache)
            for f in ("mean_ms","p95_ms"):
                y.pop(f)
            meta[k] = dict(**info,**y)
            runs[k] = q
    s = {}
    for m in t.METHODS:
        table = [meta[f"{m}_{r}"] for r in range(cfg["repeats"])]
        s[m] = {}
        for metric in ("add","adds","correct"):
            z = [row["mean"][metric] for row in table]
            s[m][metric] = dict(mean=float(np.mean(z)),span=float(np.ptp(z)),values=z)
    pairwise = {l+"/"+r:compare(runs[l],runs[r]) for l,r in combinations(runs,2)}
    keys = [k for k in runs if k.startswith(("complete","alternate"))]
    changed = [f"{l}/{r}" for l,r in combinations(keys,2)
               if any(pairwise[f"{l}/{r}"][k] is not None for k in ("events_bytes","poses_bytes","counts_bytes"))]
    return dict(inputs=first["row"]["inputs"],n=first["row"]["N"],runs=meta,stats=s,
                disagreements=changed,first=pairwise)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dest",type=Path,required=True)
    p.add_argument("--prefix",action="store_true")
    args = p.parse_args()
    cfg = check_root(args.root,args.prefix)
    panel = {k:inspect(args.root,k,cfg,args.prefix) for k in t.PANEL}
    t.write_once(args.dest,dict(panel=panel,prefix=args.prefix,driver=t.digest(__file__),
                               manifest=t.digest(args.root/"run.json")))
    for k,v in panel.items():
        print(k,v["n"],"V18 unequal",len(v["disagreements"]))
        print(v["first"]["native_0/wide_0"])
