"""Detached, paired tile replay evaluation. See TILE_PROTOCOL.md."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from benchmarks import tile_trials as trial
from benchmarks.paired_compute import suite, write_once

SEED = 7292
PICK = ["native", "strata"]
VARIANTS = ["strata_71", "strata_2486"]
OVERFLOW = ["order", "prefix"]


def insist(ok,reason):
    if not ok:
        raise ValueError(reason)


def average(rows):
    insist(bool(rows) and all(set(x)==set(rows[0]) for x in rows),"non-comparable summaries")
    return {k:float(np.mean([x[k] for x in rows])) for k in rows[0]}


def load(root,name,method,rep,policy="native"):
    p = root/f"{name}__{method}__{policy}__{rep}.json"
    r = json.loads(p.read_bytes())
    insist((r["name"],r["method"],r["policy"])==(name,method,policy),"wrong label")
    insist(r["dataset"]==trial.NAMES[name] and r["fields"]==list(trial.FIELDS),"schema")
    z = p.with_suffix(".npz")
    insist(trial.digest(z)==r["archive"],"corrupt trajectory")
    with np.load(z,allow_pickle=False) as f:
        x = dict(f)
    n,k = r["N"],len(r["objects"])
    insist(x["receipts"].shape==(n,) and x["receipts"][-1].decode()==r["inputs"],"missing receipt")
    insist(np.array_equal(x["ids"],np.arange(n)+r["first"]),"time index")
    insist(x["poses"].shape==(n,k,4,4) and np.isfinite(x["poses"]).all(),"pose")
    insist(np.array_equal(x["poses"][0],np.tile(np.eye(4),(k,1,1))),"alignment")
    insist(x["events"].shape==(n,k,len(trial.FIELDS)),"events")
    q = x["counts"]
    insist(q.shape==(n,k,5) and (np.diff(q,axis=0)>=0).all() and q[-1].tolist()==r["counts"],"counts")
    insist(np.all(q[:,:,4]==0),"inconsistent recovered tile membership")
    insist(x["ms"].shape==(n,) and np.all(x["ms"]>=0.),"timing")
    return dict(**x,row=r)


def ensure_pair(a,b):
    for key in ("name","dataset","first","N","objects","fields","inputs"):
        insist(a["row"][key]==b["row"][key],f"unpaired {key}")
    for key in ("ids","receipts"):
        insist(np.array_equal(a[key],b[key]),f"unpaired {key}")


def evaluation(seq,data,partial=False):
    r = data["row"]
    name = r["name"]
    ds = r["dataset"]
    ids = data["ids"]
    expected = list(seq.objects) if ds=="ymt" else [name]
    start = int(np.argmax(seq.valid_gt)) if ds=="ho3d" else 0
    insist(expected==r["objects"] and start==ids[0],"unexpected object or time origin")
    insist(ids[-1]==seq.num_frames-1 or partial,"incomplete video")
    for m,obj in enumerate(expected):
        if ds=="ymt":
            truth = [seq.get_gt_pose(f,obj) if seq.observable[obj][f] else None for f in ids]
            pts = seq.model_pts[obj]
        elif ds=="eoat":
            truth = [seq.gt_poses[f] for f in ids]
            pts = suite.deterministic_centered_model_pts(seq)[0]
        else:
            truth = [seq.gt_poses[f] if seq.valid_gt[f] else None for f in ids]
            pts = seq.model_pts
        valid = np.array([q is not None for q in truth])
        insist(valid[0],"no first visible alignment")
        gt = np.array([q for q in truth if q is not None],dtype=float)
        insist(np.isfinite(gt).all() and np.isfinite(pts).all(),"invalid reference")
        h = sha256()
        for item in [pts,valid,gt]:
            trial.add(h,item)
        yield m,obj,valid,gt,pts,h.hexdigest()


def score(data,gtset,cache):
    estimates,labels,scores = [],[],{}
    for m,obj,valid,gt,pts,ref in gtset:
        pred = data["poses"][valid,m] @ gt[0]
        estimates.append(pred)
        key = (ref,sha256(pred.tobytes()).hexdigest())
        if key not in cache:
            add,adds,rot,tr = suite.compute_add_adds_batch(pred,gt,pts)
            ok = (tr<50.)&(rot<5.)
            cache[key] = (ok,dict(correct=100.*float(ok.mean()),add=suite.compute_bop_auc(add),
                                  adds=suite.compute_bop_auc(adds)))
        ok,y = cache[key]
        labels.append(ok)
        scores[obj] = y
    data.update(estimates=estimates,labels=labels)
    r = data["row"]
    return dict(archive=r["archive"],counts=r["counts"],scores=scores,
                mean=average(list(scores.values())),mean_ms=r["mean_ms"],p95_ms=r["p95_ms"],
                poses=sha256(data["poses"].tobytes()).hexdigest(),
                events=sha256(data["events"].tobytes()).hexdigest())


def first(ids,cond):
    idx = np.flatnonzero(cond)
    return int(ids[idx[0]]) if len(idx) else None


def compare(a,b,gtset):
    ensure_pair(a,b)
    s = {}
    for m,obj,valid,*_ in gtset:
        p,q = a["estimates"][m],b["estimates"][m]
        dt = np.linalg.norm(p[:,:3,3]-q[:,:3,3],axis=1)*1000
        dr = np.linalg.norm(p[:,:3,:3]-q[:,:3,:3],axis=(1,2))
        degrees = np.rad2deg(2*np.arcsin(np.clip(dr/np.sqrt(8),0.,1.)))
        ev = a["events"][valid,m]!=b["events"][valid,m]
        s[obj] = dict(flip=100.*float(np.mean(a["labels"][m]!=b["labels"][m])),
                      rot5=100.*float(np.mean(degrees>5.)),tr10=100.*float(np.mean(dt>10.)),
                      event=100.*float(np.mean(ev.any(1))),mask=100.*float(np.mean(ev[:,9])),
                      worst_mm=float(dt.max()),worst_deg=float(degrees.max()))
    ids = a["ids"]
    diff = np.max(np.abs(a["poses"]-b["poses"]),axis=(1,2,3))
    event = np.any(a["events"]!=b["events"],axis=(1,2))
    return dict(mean=average(list(s.values())),scores=s,
                exact=a["poses"].tobytes()==b["poses"].tobytes(),
                events_exact=not event.any(),first_nonzero=first(ids,diff>0.),
                first_event=first(ids,event),first_large=first(ids,diff>1.e-4))


def selection(root,name):
    trials = {f"{method}{k}":load(root,name,method,k) for method in PICK for k in (0,1)}
    over = any(x["counts"][-1,:,2].any() for x in trials.values())
    return trials,over


def scene(args,name):
    data,over = selection(args.root,name)
    pairs = {m:(m+"0",m+"1") for m in PICK}
    pairs["native_fixed"] = ("native0","strata0")
    if args.xor:
        for m in VARIANTS:
            data[m] = load(args.xor,name,m,0)
            pairs[m] = ("strata0",m)
        pairs["xor_pair"] = tuple(VARIANTS)
    if args.overflow and over:
        for m in OVERFLOW:
            for j in (0,1):
                data[m+str(j)] = load(args.overflow,name,m,j)
            pairs[m] = (m+"0",m+"1")
        pairs["prefix_fixed"] = ("prefix0","strata0")
    orig = data["native0"]
    for x in data.values():
        ensure_pair(orig,x)
    seq = trial.get_scene(name)[0]
    truth = list(evaluation(seq,orig,args.partial))
    cache = {}
    runs = {key:score(x,truth,cache) for key,x in data.items()}
    comparisons = {key:compare(data[a],data[b],truth) for key,(a,b) in pairs.items()}
    return dict(name=name,dataset=trial.NAMES[name],N=len(orig["ids"]),inputs=orig["row"]["inputs"],
                evaluation={o:dict(n=int(v.sum()),reference=h) for _,o,v,_,_,h in truth},
                overflow=bool(over),runs=runs,pairs=comparisons)


def interval(x):
    a = np.asarray(x,float)
    rng = np.random.default_rng(SEED)
    mu = a[rng.integers(len(a),size=(20_000,len(a)))].mean(1)
    return [float(a.mean()),*np.percentile(mu,[2.5,97.5]).tolist()]


def summarize(scenes):
    summary = dict(n=len(scenes),frames=sum(x["N"] for x in scenes),
        visible=sum(y["n"] for x in scenes for y in x["evaluation"].values()),runs={},pairs={})
    for k in sorted({k for s in scenes for k in s["runs"]}):
        runs = [s["runs"][k] for s in scenes if k in s["runs"]]
        counts = np.sum([np.sum(y["counts"],axis=0) for y in runs],axis=0)
        summary["runs"][k] = dict(n=len(runs),counts=counts.tolist(),**average([x["mean"] for x in runs]),
                                   mean_ms=float(np.mean([x["mean_ms"] for x in runs])))
    for k in sorted({k for s in scenes for k in s["pairs"]}):
        c = [s["pairs"][k] for s in scenes if k in s["pairs"]]
        summary["pairs"][k] = dict(n=len(c),exact=sum(x["exact"] for x in c),
            events_exact=sum(x["events_exact"] for x in c),**average([x["mean"] for x in c]),
            flip_interval=interval([x["mean"]["flip"] for x in c]))
    x = [s["pairs"]["strata"]["mean"]["flip"]-s["pairs"]["native"]["mean"]["flip"] for s in scenes]
    summary["change_flip_pp"] = interval(x)
    summary["change_accuracy_pp"] = {k:interval([
        np.mean([s["runs"][f"strata{i}"]["mean"][k]-s["runs"][f"native{i}"]["mean"][k]
                 for i in (0,1)]) for s in scenes]) for k in ("correct","add","adds")}
    return summary


def manifest(root):
    m = json.loads((root/"run.json").read_bytes())
    insist(m["seed"]==trial.SEED and m["tiles"]==trial.digest(trial.tiles.__file__) and
           m["driver"]==trial.digest(trial.__file__) and m["hashes"]==suite.code_hashes() and
           m["policy"]==trial.digest(trial.paired.__file__),"code or seed mismatch")
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--xor",type=Path)
    p.add_argument("--overflow",type=Path)
    p.add_argument("--partial",action="store_true")
    p.add_argument("--names",nargs="+",choices=list(trial.NAMES))
    p.add_argument("--list-overflow",action="store_true")
    args = p.parse_args()
    names = args.names or list(trial.NAMES)
    if args.list_overflow:
        print(" ".join(s for s in names if selection(args.root,s)[1]))
        return
    insist(args.out and (args.partial or names==list(trial.NAMES)),"incomplete registry")
    runs = {k:manifest(getattr(args,k)) for k in ["root","xor","overflow"] if getattr(args,k)}
    for m in runs.values():
        insist(args.partial or not m["limit"],"short sequence")
    rows = []
    for s in names:
        x = scene(args,s)
        rows.append(x)
        print(s,x["N"],x["overflow"],[round(y["mean"]["flip"],3) for y in x["pairs"].values()],flush=True)
    groups = {d:[r for r in rows if r["dataset"]==d] for d in ["ho3d","eoat","ymt"]}
    groups.update(all=rows,overflow=[r for r in rows if r["overflow"]],clear=[r for r in rows if not r["overflow"]])
    summary = {k:summarize(v) for k,v in groups.items() if v}
    out = dict(code=trial.digest(__file__),seed=SEED,partial=args.partial,manifests=runs,summary=summary,scenes=rows)
    json.dumps(out,allow_nan=False)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    write_once(args.out,out)
    print(json.dumps(summary["all"]["change_flip_pp"]))


if __name__=="__main__":
    main()
