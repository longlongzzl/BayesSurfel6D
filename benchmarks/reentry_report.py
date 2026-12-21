"""Detached reference scoring. No decisions or inference outputs are generated here."""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from benchmarks.matched_pose import digest


def evaluate(root,base,name,mode):
    data=json.loads((root/(name+"__"+mode+".json")).read_text())
    npz=base/"ym_v20"/(name+"__"+mode+".npz")
    if data["base"]!=digest(npz):
        raise ValueError("changed baseline")
    with np.load(npz,allow_pickle=False) as z:
        stream=z["poses"]
    for j,items in enumerate(data["rows"]):
        if not items:
            continue
        with np.load(base/"ym_eval_only"/(name+"_"+str(j)+".npz"),allow_pickle=False) as truth:
            ids,y=truth["ids"],truth["y"]
        poses=stream[:,j]
        reference=np.linalg.inv(poses[ids[0]])@y[0]
        location={int(i):t for t,i in enumerate(ids)}
        def error(T,index):
            q=T@reference
            if index not in location:
                return
            target=y[location[index]]
            return [float(1000*np.linalg.norm(q[:3,3]-target[:3,3])),
                    float(np.degrees(Rotation.from_matrix(q[:3,:3]@target[:3,:3].T).magnitude()))]
        for record in items:
            i=record["i"]
            if i not in location:
                continue
            yield dict(i=i,j=j,mode=mode,name=name,base=error(poses[i],i),last=error(poses[i-1],i-1),
                       alternative=error(np.array(record["transport"]),i),record=record)


def run(root,base):
    rows=[]
    for path in sorted(root.glob("*__*.json")):
        name,mode=path.stem.rsplit("__",1)
        rows+=list(evaluate(root,base,name,mode))
    for mode in ("causal","provided"):
        use=[a for a in rows if a["mode"]==mode]
        for tag,select in [("all",lambda x:True),("prior accurate",lambda x:x and x[1]<15),
                           ("prior poor",lambda x:x and x[1]>=15),("prior unknown",lambda x:x is None)]:
            changes=[r["alternative"][1]-r["base"][1] for r in use if select(r["last"])]
            print(mode,tag,len(changes),sum(x< -5. for x in changes),sum(x>5. for x in changes))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    args=p.parse_args()
    rows=run(args.out,args.base)
    (args.out/"score.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
