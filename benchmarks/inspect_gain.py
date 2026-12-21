"""Aggregate checks for reader inspection. No RGB-D images, masks or 3-D points in this file."""
import json
from pathlib import Path
import os
import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.alignment_trials import verified
from benchmarks.matched_pose import digest
from benchmarks.tile_trials import suite

ROOT=Path(os.environ["SP"])
DEST=Path(os.environ["REPLAY"])/"models"


def read(path):
    return json.loads((ROOT/path).read_text())


def distance(pose,ids,gt):
    T=pose[ids]@np.linalg.inv(pose[ids[0]])@gt[0]
    d=1000.*np.linalg.norm(T[:,:3,3]-gt[:,:3,3],axis=1)
    a=Rotation.from_matrix(T[:,:3,:3]@gt[:,:3,:3].transpose(0,2,1))
    return np.c_[d,np.degrees(a.magnitude())]


def summarize(q):
    return dict(n=len(q),d50=float(np.median(q[:,0])),r50=float(np.median(q[:,1])),
                mean=q.mean(0).tolist(),d20=int(np.sum(q[:,0]<20)),r10=int(np.sum(q[:,1]<10)))


def compare():
    methods=dict(old="ym_v20",hold="ym_21_hold",primary="ym_21_primary",flow="ym_21_flow",window="ym_v21")
    total={k:[] for k in methods}
    records=[]
    for name in suite.YMT_SEQS:
        key=name+"__causal"
        token=read("ym_inputs/"+name+".json")["causal"]
        data={k:verified(ROOT/folder,key,token) for k,folder in methods.items()}
        v=data["window"]["events"][:,:,21:]
        for k in ("hold","primary","flow"):
            assert np.array_equal(v[:,:,:7],data[k]["events"][:,:,21:28])
        for j in range(v.shape[1]):
            if not np.any(v[:,j,5]):
                continue
            with np.load(ROOT/"ym_eval_only"/(name+"_"+str(j)+".npz")) as truth:
                ids,y=truth["ids"],truth["y"]
            err={k:distance(d["poses"][:,j],ids,y) for k,d in data.items()}
            for k,x in err.items():
                total[k].append(x[v[ids,j,6]>0])
            for i in np.flatnonzero(v[:,j,5]):
                end=next((t for t in range(i+1,len(v)) if v[t,j,5] or not v[t,j,6]),len(v))
                keep=(ids>=i)&(ids<end)
                row=dict(name=name,index=j,first=int(i),end=int(end),stats={})
                for k,x in err.items():
                    row["stats"][k]=summarize(x[keep])
                records.append(row)
    return dict(total={k:summarize(np.vstack(x)) for k,x in total.items()},cases=records)


def export():
    comp=read("ym_compare21/changes.json")["results"]
    transfer=read("transfer21/report.json")
    control=read("ym_controls21/analysis.json")["summary"]
    ablation=compare()
    saved={mode:{k:v for k,v in detail.items() if k!="rows"} for mode,detail in comp.items()}
    cases=[dict(name=r["name"],obj=r["obj"],**q) for r in comp["causal"]["rows"] for q in r["intervals"]]
    stats=dict(protocol="First mask, causal replay. Frame 0 aligned only during evaluation. No hardware.",
          cases=cases,metrics=saved,controls=control,transport=ablation,transfer=transfer['raw'],
          sources={f:digest(ROOT/f) for f in ("ym_v21/run.json","transfer21/run.json","ym_score21/v21.json",
                     "ym_compare21/changes.json","transfer21/report.json","ym_controls21/analysis.json")})
    film=read("axis_film.json")
    out=[[[m.get("translation_mm"),m.get("rotation_deg")] for m in [r["single"],r["triple"]]] for r in film]
    (DEST/"V21.json").write_text(json.dumps(stats,indent=2,allow_nan=False))
    (DEST/"D42-axis-frames.js").write_text("window.axisFrames="+json.dumps(out,allow_nan=False)+";\n")
    print("data",len(out))
    for k,v in ablation["total"].items():
        print(k,v)


if __name__=="__main__":
    export()
