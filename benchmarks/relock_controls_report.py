"""Detached labels for randomly scheduled challenge and unchanged re-entry probes."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from benchmarks.matched_pose import digest
from benchmarks.tile_trials import suite
from benchmarks.matched_masks import write_once


def judge(root,base):
    rows=[]
    for name in suite.YMT_SEQS:
        proposals=json.loads((root/(name+".json")).read_text())
        if proposals["used"]!=digest(base/"ym_return02"/(name+"__causal.npz")):
            raise ValueError("changed intervention times")
        for j,group in enumerate(proposals["rows"]):
            with np.load(base/"ym_eval_only"/(name+"_"+str(j)+".npz"),allow_pickle=False) as f:
                ids,y=f["ids"],f["y"]
            assert ids[0]==0
            lookup={int(x):y[k] for k,x in enumerate(ids)}
            for row in group:
                i=row["i"]
                def errors(value):
                    if value is None or i not in lookup:
                        return None
                    T=np.array(value)@y[0]
                    truth=lookup[i]
                    return [float(1000.*np.linalg.norm(T[:3,3]-truth[:3,3])),
                            float(np.degrees(Rotation.from_matrix(T[:3,:3]@truth[:3,:3].T).magnitude()))]
                item=dict(name=name,j=j,i=i,visible=i in lookup,observed=errors(row["original"]),
                          jump=bool(row["jump"]),active=bool(row["active"]),perturbed=errors(row["injected"]))
                for kind,data in zip(("normal","forced"),row["trials"]):
                    item[kind]=dict(proposal=data["output"] is not None,error=errors(data["output"]))
                rows.append(item)
                if item["normal"]["proposal"]:
                    print(name,j,i,item["observed"],item["normal"]["error"])
    def good(x):
        return x and x[0]<20. and x[1]<10.
    outcome=dict()
    for key,selected in (("all",rows),("visible",[r for r in rows if r["visible"]]),
                         ("accurate",[r for r in rows if good(r["observed"])])):
        for kind in ("normal","forced"):
            accepted=[r for r in selected if r[kind]["proposal"]]
            scored=[r for r in accepted if r["visible"]]
            result=dict(N=len(selected),accepted=len(accepted),scored=len(scored),
                        within=sum(bool(good(r[kind]["error"])) for r in scored))
            print(key,kind,result)
            outcome[key+"_"+kind]=result
    return dict(summary=outcome,rows=rows,score=digest(__file__))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    out=judge(a.out,a.base)
    write_once(a.out/"analysis.json",out)
