"""Evaluate fixed-point replays and order sensitivity separately from trajectory generation."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from benchmarks import integral_trials as it
from benchmarks import order_risk as risk
from benchmarks import tile_report as tr
from benchmarks.tile_report import average,insist

SEED = 7294
METHODS = ("integral","integral_71","integral_2486")


def interval(x):
    a = np.asarray(x,float)
    draws = np.random.default_rng(SEED).integers(0,len(a),(20000,len(a)))
    return [float(a.mean()),*np.percentile(a[draws].mean(axis=1),[2.5,97.5]).tolist()]


def manifest(root,baseline):
    m = json.loads((root/"run.json").read_bytes())
    for k in ("seed","limit","torch","numpy","cuda","gpu","tiles","policy","hashes"):
        insist(baseline[k]==m[k],f"mismatched {k}")
    insist(m["original"]==baseline["driver"] and m["driver"]==it.digest(it.__file__)
           and m["integral"]==it.digest(it.integral.__file__),"integral code mismatch")
    return m


def inputs(args):
    base = tr.manifest(args.base)
    xor = tr.manifest(args.xor)
    for k in ("seed","limit","torch","numpy","cuda","gpu","tiles","policy","hashes","driver","names"):
        insist(base[k]==xor[k],f"changed {k}")
    conf = dict(base=base,xor=xor,integral=manifest(args.integral,base))
    if args.rep:
        conf["rep"] = manifest(args.rep,base)
    for k,m in conf.items():
        insist(m["names"]==base["names"] and m["policies"]==["native"],k)
    insist(set(base["methods"])==set(tr.PICK) and base["repeats"]==2,"baseline")
    insist(set(xor["methods"])==set(tr.VARIANTS) and xor["repeats"]==1,"xor")
    insist(set(conf["integral"]["methods"])==set(METHODS) and conf["integral"]["repeats"]==1,"methods")
    if args.rep:
        insist(conf["rep"]["methods"]==["integral"] and conf["rep"]["repeats"]==1,"repeat")
    insist(args.partial or (base["names"]==list(it.NAMES) and not base["limit"]),"partial input")
    return conf


def prompt(scene,baseline):
    seq,names,t,box,prompts = scene
    h = sha256()
    it.add(h,seq.K)
    if box is not None:
        it.add(h,box)
    for p in sorted(prompts):
        it.add(h,prompts[p])
    rgb,depth = seq.get_rgb(t),seq.get_depth(t)
    for x in (t,rgb,depth):
        it.add(h,x)
    insist(h.hexdigest()==baseline["receipts"][0].decode(),"changed first measurement")
    points = risk.anchors(depth,seq.K,box,prompts)
    insist(len(points)==len(names),"missing anchor")
    return points


def exact(a,b):
    return {k:(a[k].dtype==b[k].dtype and a[k].tobytes()==b[k].tobytes())
            for k in ("poses","events","counts")}


def evaluate(name,args,traces,index):
    runs,_ = tr.selection(args.base,name)
    for m in tr.VARIANTS:
        runs[m] = tr.load(args.xor,name,m,0)
    for m in METHODS:
        runs[m] = tr.load(args.integral,name,m,0)
    if args.rep:
        runs["repeat"] = tr.load(args.rep,name,"integral",0)
    x = runs["strata0"]
    for m,r in runs.items():
        tr.ensure_pair(x,r)
    scene = it.get_scene(name)
    origin = prompt(scene,x)
    poses = lambda m:runs[m]["poses"]
    scores = risk.rank_scores(x["poses"],poses("strata_71"),poses("strata_2486"),
                              poses("native0"),poses("native1"),x["events"][:,:,-1],origin)
    # Only now does detached grading consult object pose annotations.
    labels = list(tr.evaluation(scene[0],x,args.partial))
    cache = {}
    metrics = {m:tr.score(r,labels,cache) for m,r in runs.items()}
    instances = {}
    for j,obj,valid,_,_,ref in labels:
        correct = x["labels"][j]
        inputs = {k:v[valid,j] for k,v in scores.items()}
        key = f"s{index:02d}_o{j:02d}"
        traces[key] = np.column_stack([x["ids"][valid],correct,
                                      *[inputs[k] for k in ("order","native","speed","state")]])
        instances[obj] = dict(anchor=origin[j].tolist(),n=int(valid.sum()),reference=ref,
                              trace=key,risks=risk.risks(inputs,correct))
    order = [*METHODS[1:]]+(["repeat"] if args.rep else [])
    checks = {k:exact(runs["integral"],runs[k]) for k in order}
    audit = {k:tr.compare(runs["integral"],runs[k],labels)
             for k in [*order,"strata0","native0"]}
    return dict(name=name,dataset=it.NAMES[name],frames=len(x["ids"]),inputs=x["row"]["inputs"],
                checks=checks,instances=instances,accuracy=metrics,comparisons=audit,
                risks=average([s["risks"] for s in instances.values()]))


def summary(rows):
    r = [x["risks"] for x in rows]
    paired = {k:interval([s["order_80"]-s[k+"_80"] for s in r]) for k in ("speed","state","native")}
    curves = {k:{str(p):interval([s[f"{k}_{p}"] for s in r]) for p in risk.LEVELS}
              for k in ("speed","state","order","native")}
    consistency = {}
    for m in rows[0]["checks"]:
        c = [x["checks"][m] for x in rows]
        consistency[m] = {k:sum(x[k] for x in c) for k in c[0]}
        consistency[m]["all"] = sum(all(x.values()) for x in c)
    means = {m:average([x["accuracy"][m]["mean"] for x in rows]) for m in rows[0]["accuracy"]}
    diffs = {}
    for base in ("strata","native"):
        diffs[base] = {}
        for k in ("correct","add","adds"):
            d = [a["integral"]["mean"][k]-.5*(a[base+"0"]["mean"][k]+a[base+"1"]["mean"][k])
                 for a in (x["accuracy"] for x in rows)]
            diffs[base][k] = interval(d)
    return dict(sequences=len(rows),frames=sum(x["frames"] for x in rows),
                visible=sum(v["n"] for x in rows for v in x["instances"].values()),
                instances=sum(len(x["instances"]) for x in rows),curves=curves,order_minus=paired,
                risks=average(r),consistency=consistency,accuracy=means,integral_minus=diffs)


def main():
    p = argparse.ArgumentParser()
    for key in ("base","xor","integral","rep","out"):
        p.add_argument("--"+key,type=Path,required=key!="rep")
    p.add_argument("--partial",action="store_true")
    args = p.parse_args()
    conf = inputs(args)
    rows,traces = [],{}
    for j,name in enumerate(conf["base"]["names"]):
        row = evaluate(name,args,traces,j)
        print(name,row["frames"],row["checks"],flush=True)
        rows.append(row)
    groups = {z:[x for x in rows if x["dataset"]==z] for z in ("ho3d","eoat","ymt")}
    groups.update(all=rows)
    panels = {k:summary(v) for k,v in groups.items() if v}
    args.out.mkdir(parents=True,exist_ok=True)
    bank = args.out/"order_risk.npz"
    if bank.exists():
        with np.load(bank,allow_pickle=False) as f:
            insist(set(f.files)==set(traces) and all(np.array_equal(f[k],v) for k,v in traces.items()),
                   "changed risk history")
    else:
        it.write_npz(bank,**traces)
    data = dict(seed=SEED,partial=args.partial,manifests=conf,code=it.digest(__file__),
                score=it.digest(risk.__file__),grading=it.digest(tr.__file__),rows=rows,
                trace=it.digest(bank),columns=["frame","correct","order","native","speed","state"],
                summary=panels)
    json.dumps(data,allow_nan=False)
    it.write_once(args.out/"integral.json",data)
    print(panels["all"]["order_minus"]["speed"],panels["all"]["consistency"])


if __name__=="__main__":
    main()
