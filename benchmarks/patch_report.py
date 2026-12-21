"""Paired offline pose errors on fixed reconstruction frames, detached from the solver."""
import os,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks import patch_trials as trial
from benchmarks.readout_report import truth
from benchmarks.matched_pose import digest

ORDER=["initial",*trial.MODES]


def errors(pose,y):
    p=pose@np.linalg.inv(pose[0])@y[0]
    d=np.linalg.norm(p[:,:3,3]-y[:,:3,3],axis=1)*1.e3
    R=Rotation.from_matrix(p[:,:3,:3]@y[:,:3,:3].transpose(0,2,1))
    return np.c_[d,np.degrees(R.magnitude())]


def metrics(arr):
    result={}
    for i,k in enumerate(ORDER):
        v=arr[:,i]
        s=dict(n=len(v),median=np.median(v,0).tolist(),mean=np.mean(v,0).tolist(),
               p95=np.percentile(v,95,axis=0).tolist(),above45=int(sum(v[:,1]>=45)))
        for a,b in ((20,10),(10,5),(5,3)):
            old=(arr[:,0]<[a,b]).all(1)
            now=(v<[a,b]).all(1)
            s[f"both_{a}_{b}"]=dict(total=int(now.sum()),gained=int(np.sum(now&~old)),
                       lost=int(np.sum(~now&old)),percent=float(100*now.mean()))
        result[k]=s
    return result


def report(root,dest):
    rows=[]
    groups={k:[] for k in trial.DIR}
    for g,name,j in trial.jobs(root):
        data,stamp=trial.load(root,g,name,j)
        frames=data["frame"]
        ids,y=list(truth(root,g,name))[j]
        good,fi,ti=np.intersect1d(frames,ids,return_indices=True)
        assert good[0]==0 and len(good)>1 and np.all(np.diff(frames)>0)
        selected=[data["initial"]]+[data[k+"_pose"] for k in trial.MODES]
        assert all(np.array_equal(m[0],np.eye(4)) for m in selected)
        a=np.stack([errors(m[fi],y[ti]) for m in selected],axis=1)
        assert np.isfinite(a).all()
        groups[g].append(a)
        s=metrics(a)
        print(g+str(len(groups[g])),len(good),*[f'{k} {np.round(r["median"],1).tolist()} {r["both_10_5"]["total"]}' for k,r in s.items()])
        rows.append(dict(group=g,sequence=name,slot=j,frames=len(frames),stamp=stamp["hash"],scores=s))
    summary={}
    groups["all"]=sum(groups.values(),[])
    for key,blocks in groups.items():
        stats=metrics(np.concatenate(blocks))
        summary[key]=stats
        for k,s in stats.items():
            print(key,k,s["n"],np.round(s["median"],3),np.round(s["p95"],3),
                  *[s[f]["total"] for f in ("both_20_10","both_10_5","both_5_3")])
    assert len(rows)==41
    for group in trial.DIR:
        reference=json.loads((dest/f"registered_{group}.json").read_text())
        previous=[(r["sequence"],r["slot"],r["methods"]["current"]["frames"]) for r in reference["rows"]]
        assert previous==[(r["sequence"],r["slot"],r["frames"]) for r in rows if r["group"]==group]
    doc=dict(summary=summary,rows=rows,source=trial.signature(),scorer=digest(__file__),
        notes="Development results for batch refinements only. Same frames as current measured point maps. "
              "Held depth frames do not enter refinement. The causal tracker observed all frames. "
              "Each result aligned with the labelled pose at frame zero for scoring. "
              "Thresholds in mm and degrees, strict. HO3D views are synchronized within 4 episodes.")
    (dest/"photometric_pose.json").write_text(json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    report(Path(os.environ["SP"]),Path(os.environ["VROOT"])/"evidence/perception")
