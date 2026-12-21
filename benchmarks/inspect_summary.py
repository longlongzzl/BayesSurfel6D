"""Offline display data. The evaluation mesh and reference poses are never tracking inputs."""
import argparse
from pathlib import Path
import json
import os
import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.alignment_trials import verified
from benchmarks.paired_compute import suite
from benchmarks.matched_pose import digest
from benchmarks.matched_score import paired

D=Path(os.environ["SP"])
ROOT=Path(os.environ["REPLAY"])
METRICS=("trans","angle","joint","step")


def errors(gt,pred,ids):
    est=pred[ids]@np.linalg.inv(pred[0])@gt[0]
    d=np.linalg.norm(est[:,:3,3]-gt[:,:3,3],axis=1)*1000.
    def rotation(a):
        return Rotation.from_matrix(a[:,:3,:3])
    a,b=rotation(est),rotation(gt)
    r=np.rad2deg((a*b.inv()).magnitude())
    paired_frames=np.diff(ids)==1
    turn=np.rad2deg((a[1:]*a[:-1].inv()*(b[1:]*b[:-1].inv()).inv()).magnitude())[paired_frames]
    pct=lambda x:float(np.mean(x)*100.)
    return dict(trans=pct(d<20.),angle=pct(r<10.),joint=pct((r<5.)&(d<50.)),
                medT=float(np.median(d)),medR=float(np.median(r)),step=pct(turn<10.),
                jumps=int((turn>22.).sum()),N=len(ids))


def report(prediction,baseline_key='ym_complete'):
    result={k:[] for k in ("causal","provided")}
    differences={k:{} for k in result}
    for name in suite.YMT_SEQS:
        seq=suite.YCBMultiTrackSequence(f"{suite.ROOT_YMT}/{name}",suite.ROOT_MODELS)
        meta=json.loads((D/"ym_inputs"/(name+".json")).read_bytes())
        for mode,rows in result.items():
            key=name+"__"+mode
            baseline=verified(D/baseline_key,key,meta[mode])
            test=verified(D/prediction,key,meta[mode])
            for j,obj in enumerate(seq.objects):
                ids=np.flatnonzero(seq.observable[obj])
                assert ids[0]==0 and obj==meta["objects"][j]
                gt=np.asarray([seq.get_gt_pose(i,obj) for i in ids],np.float64)
                before,after=[errors(gt,a["poses"][:,j],ids) for a in (baseline,test)]
                v20=prediction=="ym_v20"
                corrected=np.zeros(len(ids),bool)
                if v20:
                    corrected=test["events"][ids,j,15]>0
                rows.append(dict(name=name,obj=obj,before=before,after=after,
                       affected=int(corrected.sum()),held=int((test["events"][ids,j,20 if v20 else 6]>0).sum())))
    for mode,values in result.items():
        assert len(values)==19 and sum(r["after"]["N"] for r in values)==24848
        for metric in METRICS:
            differences[mode][metric]=paired([np.mean([r["after"][metric]-r["before"][metric]
                      for r in values if r["name"]==s]) for s in suite.YMT_SEQS])
        print(mode,len(values),{m:[round(np.mean([r[k][m] for r in values]),2)
              for k in ("before","after")] for m in METRICS})
    return dict(rows=result,delta=differences)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prediction",default="ym_v19")
    p.add_argument("--new",action="store_true")
    p.add_argument("--clips",nargs="+",default=["bottle","box-drift","box-return","mixed","stable"])
    args=p.parse_args()
    summary=report(args.prediction)
    if args.new:
        summary["recovery"]=report("ym_v20","ym_v19")
        args.clips+=["plane"]
    clips={}
    for key in args.clips:
        meta=json.loads((ROOT/"real"/(key+".json")).read_bytes())
        assert meta["hash"]==digest(ROOT/"real"/(key+".mp4"))
        clips[key]=meta
    path=ROOT/"real"/"index.js"
    path.write_text("window.tracks="+json.dumps(dict(**summary,clips=clips),ensure_ascii=False,
                        separators=(',',':'),allow_nan=False)+";\n")
    (D/("ym_v20" if args.new else args.prediction)/"review.json").write_text(json.dumps(summary,indent=2))
