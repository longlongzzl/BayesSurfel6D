"""Detached full YMT mesh scores. Reuse only hash-verified errors of identical poses."""
from pathlib import Path
import argparse
import json
import os

import numpy as np
from benchmarks import matched_score
from benchmarks.matched_score import stats,errors_for,paired
from benchmarks.matched_pose import digest
from benchmarks.transfer_report import harm,METRICS
from benchmarks.tile_trials import suite
from benchmarks.readout_report import truth,error
from benchmarks.bank_report import observations


def exact(vertices,ids,y,base,pose,reference):
    keep=np.all(base[ids]==pose[ids],axis=(1,2))
    assert keep[0] and len(keep)==len(reference)
    # Recompute one equal frame at the start as a scale/convention control.
    take=~keep
    take[0]=True
    result=reference.copy()
    result[take]=errors_for(vertices,ids[take],y[take],pose)
    np.testing.assert_allclose(result[0,:4],reference[0,:4],rtol=0.,atol=1.e-6)
    whole=error(pose,y,ids)
    np.testing.assert_allclose(result[:,2:4],whole[:,:2]*[.001,1.],rtol=0.,atol=.0001)
    result[:,4]=np.where(np.isfinite(whole[:,2]),whole[:,2],np.inf)
    return result


def evaluate(root,dest,predictor,tag):
    folder=root/"ym_score21"
    baseline=json.loads((folder/"v21.json").read_text())["rows"]
    rows=[]
    for name in suite.YMT_SEQS:
        key=name+"__causal__v21"
        states,checks=observations(root,"ym",name)
        rec=baseline[key]
        assert rec["inputs"]==checks["inputs"] and rec["pred"]==checks["base"]
        p=states["primary"]["poses"]
        q,sign=predictor(root,name,states,checks)
        assert p.shape==q.shape and np.isfinite(q).all()
        seq=suite.YCBMultiTrackSequence(str(Path(suite.ROOT_YMT)/name),suite.ROOT_MODELS)
        for j,(ids,y) in enumerate(truth(root,"ym",name)):
            obj=seq.objects[j]
            record=rec["objects"][j]
            mesh=np.ascontiguousarray(seq.model_pts[obj],np.float64)
            assert record["instance"]==obj and len(mesh)==record["vertices"]
            assert np.array_equal(ids,np.flatnonzero(seq.observable[obj]))
            ref=np.stack([seq.get_gt_pose(i,obj) for i in ids])
            np.testing.assert_allclose(ref,y,rtol=0.,atol=1.e-6)
            file=folder/f"{key}__{j}.npz"
            assert digest(file)==record["err_sha"]
            with np.load(file,allow_pickle=False) as old:
                assert np.array_equal(ids,old["ids"])
                a=old["err"]
            b=exact(mesh,ids,ref,p[:,j],q[:,j],a)
            count=int(np.any(p[ids,j]!=q[ids,j],axis=(1,2)).sum())
            rows.append(dict(name=name,object=obj,slot=j,vertices=len(mesh),changed=count,**harm(a,b),
                             reference=record["err_sha"],prediction=sign,rates=[stats(ids,a),stats(ids,b)]))
        print(name[:29],len(rows),flush=True)
    assert len(rows)==19 and sum(r["rates"][0]["N"] for r in rows)==24848
    out=dict(source=digest(__file__),scorer=digest(matched_score.__file__),baseline=digest(folder/"v21.json"),
             policy=tag,rows=rows,alignment="pose at frame zero only",names=["V21",tag],
             metrics="per-sequence full-vertex ADD and ADD-S AUC to 100 mm. No visibility subsampling.")
    for m in METRICS:
        each=np.array([[s[m] for s in r["rates"]] for r in rows])
        seqs=np.array([each[[r["name"]==name for r in rows]].mean(0) for name in suite.YMT_SEQS])
        out[m]=dict(sequence=seqs.mean(0).tolist(),instance=each.mean(0).tolist(),pair=paired(seqs[:,1]-seqs[:,0]))
        print(m,seqs.mean(0).round(4),np.round(out[m]["pair"]["ci"],4))
    dest.mkdir(exist_ok=True,parents=True)
    (dest/(tag+"_mesh.json")).write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    return out


def bounded(root,name,states,checks):
    return states["bounded"]["poses"],checks["bounded"]


if __name__=="__main__":
    evaluate(Path(os.environ["SP"]),Path(os.environ["VROOT"])/"evidence/perception",bounded,"v23")
