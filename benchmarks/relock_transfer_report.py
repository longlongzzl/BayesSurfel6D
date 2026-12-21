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


def eoat(root,dest):
    result=[]
    for name in suite.EOAT_SEQS:
        key=name+"__causal"
        meta=json.loads((root/"inputs"/(name+".json")).read_text())
        base=verified(root/"v18",key,meta["causal"])
        new=verified(root/"v20",key,meta["causal"])
        extra=verified(dest,key,meta["causal"])
        assert np.array_equal(new["events"],extra["events"][:,0,:21])
        seq=suite.YCBInEOATSequence(str(Path(suite.ROOT_EOAT)/name),suite.ROOT_MODELS)
        assert seq.num_frames==len(new["poses"])==len(base["poses"])
        ids=np.array([i for i,p in enumerate(seq.gt_poses) if p is not None])
        gt=np.array([seq.gt_poses[i] for i in ids],float)
        centered,_,_=suite.deterministic_centered_model_pts(seq)
        poses=[new['poses'],extra['poses'][:,0]]
        row=dict(name=name,n=len(ids),affected=int((extra["events"][ids,0,27]>0).sum()),
                 altered20=int(np.any(abs(poses[0][ids]-poses[1][ids])>1.e-6,axis=(1,2)).sum()))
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
        print(name,row['n'],row['altered20'],row['affected'],np.round([z['add'] for z in row['centered']],2),flush=True)
    out=dict(rows=result,old=digest(root/"run.json"),run=digest(dest/"run.json"),score=digest(__file__),
             convention="First mask, first pose aligned for scoring only. Deterministic surface sample and fixed AUC cap 100 mm.")
    for k in ("centered","raw"):
        out[k]={}
        for metric in METRICS:
            x=np.array([[s[metric] for s in row[k]] for row in result])
            out[k][metric]=dict(mean=x.mean(0).tolist(),paired=paired_nine(x[:,-1]-x[:,0]))
            print(k,metric,x.mean(0).round(3))
    write_once(dest/"report.json",out)



if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--base",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    eoat(args.base/"transfer20",args.out)
