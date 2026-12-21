"""Score frozen archives only. This process does not construct or update any tracker."""
import argparse
import json
from pathlib import Path
from itertools import product

import numpy as np

from benchmarks.alignment_trials import verified
from benchmarks.paired_compute import suite
from benchmarks.matched_pose import digest
from benchmarks.matched_score import errors_for,stats,paired
from benchmarks.matched_masks import write_once

METRICS=("add","adds","adds20","pose5","rot10","trans20","turn10")


def harm(a,b):
    pairs={}
    for title,idx,cut in (("mm20",2,.02),("deg10",3,10.),("adds20",1,.02)):
        before,after=a[:,idx]<cut,b[:,idx]<cut
        pairs[title]=dict(lost=int(sum(before&~after)),gained=int(sum(after&~before)))
    for title,x in (("prev",a),("next",b)):
        pairs[title]=dict(flips=int(sum((x[:,2]<.02)&(x[:,3]>90.))),
                          jumps=int(sum(np.isfinite(x[:,4])&(x[:,4]>22.))))
    return pairs


def paired_nine(delta):
    assert delta.shape==(9,) and np.isfinite(delta).all()
    rng=np.random.default_rng(7130)
    ci=np.quantile(delta[rng.integers(0,9,(20000,9))].mean(1),[.025,.975])
    signs=np.array(list(product([-1.,1.],repeat=9)))
    p=np.mean(np.abs(signs@delta)>=abs(delta.sum())-1.e-10)
    return dict(pp=float(delta.mean()),ci=ci.tolist(),p=float(p),positive=int((delta>0).sum()))


def eoat(root):
    result=[]
    for name in suite.EOAT_SEQS:
        key=name+"__causal"
        meta=json.loads((root/"inputs"/(name+".json")).read_text())
        base=verified(root/"v18",key,meta["causal"])
        new=verified(root/"v20",key,meta["causal"])
        seq=suite.YCBInEOATSequence(str(Path(suite.ROOT_EOAT)/name),suite.ROOT_MODELS)
        assert seq.num_frames==len(new["poses"])==len(base["poses"])
        ids=np.array([i for i,p in enumerate(seq.gt_poses) if p is not None])
        gt=np.array([seq.gt_poses[i] for i in ids],float)
        centered,_,_=suite.deterministic_centered_model_pts(seq)
        poses=[base['poses'][:,0],new['v19'],new['poses']]
        row=dict(name=name,n=len(ids),affected=int((new["events"][ids,15]>0).sum()),
                 altered18=int(np.any(abs(poses[0][ids]-poses[1][ids])>1.e-6,axis=(1,2)).sum()))
        for k,pts in (("centered",centered),("raw",seq.model_pts)):
            errors=[]
            for j,pose in enumerate(poses):
                if j and np.array_equal(pose,poses[j-1]):
                    errors.append(errors[-1])
                else:
                    errors.append(errors_for(pts,ids,gt,pose))
            row[k]=[stats(ids,err) for err in errors]
            row[k+"_changes"]=[harm(a,b) for a,b in zip(errors,errors[1:])]
        result.append(row)
        print(name,row['n'],row['altered18'],row['affected'],np.round([z['add'] for z in row['centered']],2),flush=True)
    out=dict(rows=result,run=digest(root/"run.json"),score=digest(__file__),
             convention="First mask, first pose aligned for scoring only. Deterministic surface sample and fixed AUC cap 100 mm.")
    for k in ("centered","raw"):
        out[k]={}
        for metric in METRICS:
            x=np.array([[s[metric] for s in row[k]] for row in result])
            out[k][metric]=dict(mean=x.mean(0).tolist(),paired=paired_nine(x[:,-1]-x[:,0]))
            print(k,metric,x.mean(0).round(3))
    write_once(root/"report.json",out)


def compare(root):
    pa,pb=root/"ym_score19",root/"ym_score20"
    checks={}
    for mode in ("causal","provided"):
        changes=[]
        for name in suite.YMT_SEQS:
            key=name+"__"+mode
            meta=json.loads((root/"ym_inputs"/(name+".json")).read_text())
            a=verified(root/"ym_v19",key,meta[mode])
            b=verified(root/"ym_v20",key,meta[mode])
            assert np.array_equal(a["events"],b["events"][:,:,:12])
            for j,obj in enumerate(meta["objects"]):
                with np.load(pa/f"{key}__v19__{j}.npz") as x,np.load(pb/f"{key}__v20__{j}.npz") as y:
                    ids=x["ids"]
                    assert np.array_equal(ids,y["ids"])
                    use=b["events"][ids,j,15]>0
                    assert np.array_equal(a["poses"][ids[~use],j],b["poses"][ids[~use],j])
                    row=dict(name=name,obj=obj,n=len(ids),affected=int(use.sum()),**harm(x["err"],y["err"]))
                    row["scores"]=[stats(ids,d["err"]) for d in (x,y)]
                changes.append(row)
                if row["affected"]:
                    print(mode,name,obj,{k:row[k] for k in ("affected","deg10","mm20","adds20","prev","next")})
        assert len(changes)==19 and sum(x["n"] for x in changes)==24848
        checks[mode]=dict(rows=changes)
        for metric in METRICS:
            seqs=np.array([np.mean([[s[metric] for s in r["scores"]] for r in changes if r["name"]==name],0)
                           for name in suite.YMT_SEQS])
            checks[mode][metric]=dict(means=seqs.mean(0).tolist(),paired=paired(seqs[:,1]-seqs[:,0]))
            print(mode,metric,seqs.mean(0).round(3))
    write_once(pb/"changes.json",checks)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--eoat",type=Path)
    ap.add_argument("--compare",type=Path)
    args=ap.parse_args()
    if args.eoat:
        eoat(args.eoat)
    if args.compare:
        compare(args.compare)
