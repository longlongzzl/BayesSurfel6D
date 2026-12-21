"""Detached equality, accuracy and error-risk diagnostics for complete membership."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks import complete_trials as ct
from benchmarks import integral_report as prior
from benchmarks import tile_report as tr
from benchmarks import order_risk as risk
from benchmarks.tile_report import average,insist


def inputs(args):
    base = tr.manifest(args.base)
    old = prior.manifest(args.integral,base)
    new = json.loads((args.complete/"run.json").read_bytes())
    for key in ("names","seed","limit","torch","cuda","numpy","gpu","tiles","hashes","policy"):
        insist(base[key]==old[key]==new[key],f"changed {key}")
    insist(new["complete"]==ct.digest(ct.complete.__file__) and new["driver"]==ct.digest(ct.__file__),
           "changed complete driver")
    insist(new["integral"]==old["integral"] and new["original"]==base["driver"],"changed CUDA or loader")
    insist(set(old["methods"])==set(prior.METHODS) and set(new["methods"])==set(ct.METHODS),"protocol")
    insist(old["policies"]==new["policies"]==base["policies"]==["native"],"policy control")
    insist(base["repeats"]==2 and old["repeats"]==new["repeats"]==1,"repeats")
    insist(base["names"]==list(ct.NAMES) and base["limit"]==0,"incomplete run")
    return dict(base=base,integral=old,complete=new)


def changes(a,b):
    insist(a.shape==b.shape and a.dtype==b.dtype,"mismatched arrays")
    raw = lambda x: np.ascontiguousarray(x).view(np.uint8).reshape(len(x),-1)
    return (raw(a)!=raw(b)).any(1)


def exposure(full,old):
    def f(mask):
        return tr.first(full["ids"],mask)
    status = (full["counts"][:,:,2].sum(1)>0)|(old["counts"][:,:,2].sum(1)>0)
    where = changes(full["poses"],old["poses"])|changes(full["events"],old["events"])
    q = full["counts"][:,:,2].sum(1)
    return dict(first_dense=f(status),first_change=f(where),prefix_changes=int((where&~status).sum()),
                dense_frames=int((np.diff(q,prepend=0)>0).sum()),
                counts=full["counts"][-1].sum(0).tolist())


def inspect(name,args,traces,index):
    runs,_ = tr.selection(args.base,name)
    runs["integral"] = tr.load(args.integral,name,"integral",0)
    runs.update({k:tr.load(args.complete,name,k,0) for k in ct.METHODS})
    full,old = runs["complete"],runs["integral"]
    for run in runs.values():
        tr.ensure_pair(full,run)
    checks = {m:prior.exact(full,runs[m]) for m in ct.METHODS if m!="complete"}
    info = exposure(full,old)
    scene = ct.get_scene(name)
    origin = prior.prompt(scene,full)
    poses = full["poses"]
    past = np.concatenate((poses[:1],poses[:-1]))
    scores = dict(order=risk.disagreement(poses,old["poses"],origin),
                  speed=risk.disagreement(poses,past,origin),state=full["events"][:,:,-1])
    pose_same = (poses==old["poses"]).all(axis=(2,3))
    # No label is read in the disagreement or exposure functions.
    refs = list(tr.evaluation(scene[0],full))
    cache = {}
    rows = {m:tr.score(data,refs,cache) for m,data in runs.items()}
    objects = {}
    for j,obj,valid,_,_,ref in refs:
        correct = full["labels"][j]
        metrics = {k:v[valid,j] for k,v in scores.items()}
        reliability = risk.risks(metrics,correct)
        low = metrics["order"]<=1.
        same = pose_same[valid,j]
        key = f"s{index:02d}_o{j:02d}"
        traces[key] = np.column_stack((full["ids"][valid],correct,same,metrics["order"],metrics["speed"],
                                       metrics["state"]))
        objects[obj] = dict(n=len(correct),reference=ref,trace=key,risks=reliability,
                            failed=int((~correct).sum()),same=int(same.sum()),low=int(low.sum()),
                            missed_equal=int((~correct&same).sum()),missed_low=int((~correct&low).sum()))
    return dict(name=name,frames=len(poses),inputs=full["row"]["inputs"],dataset=ct.NAMES[name],
                checks=checks,exposure=info,instances=objects,accuracy=rows,
                risks=average([r["risks"] for r in objects.values()]))


def summary(rows):
    def avg(metric):
        return average([r[metric] for r in rows])
    counts = np.asarray([r["exposure"]["counts"] for r in rows]).sum(0)
    frames = sum(r["frames"] for r in rows)
    prefix = [r["name"] for r in rows if r["exposure"]["prefix_changes"]]
    equality = {k:sum(all(r["checks"][k].values()) for r in rows) for k in rows[0]["checks"]}
    aggregate = {k:sum(x[k] for r in rows for x in r["instances"].values())
                 for k in ("n","failed","low","same","missed_low","missed_equal")}
    d = {}
    for m,names in dict(native=("native0","native1"),strata=("strata0","strata1"),
                        integral=("integral",)).items():
        d[m] = {}
        for k in ("add","adds","correct"):
            d[m][k] = prior.interval([x["complete"]["mean"][k]-
                                      np.mean([x[t]["mean"][k] for t in names])
                                      for x in (r["accuracy"] for r in rows)])
    curves = {k:prior.interval([r["risks"]["order_80"]-r["risks"][k+"_80"] for r in rows])
              for k in ("speed","state")}
    return dict(sequences=len(rows),frames=frames,counts=counts.tolist(),prefix_violations=prefix,
                promoted_frames=sum(r["exposure"]["dense_frames"] for r in rows),
                identical=equality,diagnostics=aggregate,complete_minus=d,risks=avg("risks"),
                cap_minus=curves,accuracy={m:average([r["accuracy"][m]["mean"] for r in rows])
                                           for m in rows[0]["accuracy"]})


def main():
    p = argparse.ArgumentParser()
    for m in ("base","integral","complete","out"):
        p.add_argument("--"+m,type=Path,required=True)
    args = p.parse_args()
    conf = inputs(args)
    rows,arrays = [],{}
    for i,name in enumerate(conf["base"]["names"]):
        row = inspect(name,args,arrays,i)
        rows.append(row)
        print(name,row["exposure"],flush=True)
    groups = {k:summary([r for r in rows if r["dataset"]==k]) for k in sorted(set(ct.NAMES.values()))}
    groups["all"] = summary(rows)
    path = args.out/"membership.npz"
    ct.write_npz(path,**arrays)
    result = dict(manifest=conf,summary=groups,records=rows,archive=ct.digest(path),
                  report=ct.digest(__file__),risk=ct.digest(risk.__file__))
    ct.write_once(args.out/"complete.json",result)
    print(groups["all"]["identical"],groups["all"]["prefix_violations"])


if __name__=="__main__":
    main()
