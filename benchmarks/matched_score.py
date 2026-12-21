"""Offline whole-mesh paired scoring. The worker has no tracking dependency."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

METRICS = ("adds","add","ref_adds","ref_add","adds20","pose5","rot10","trans20","turn10")


def auc(values,cut=.1):
    errors = np.asarray(values,dtype=float)
    assert (errors>=0).all() and len(errors)>0
    exact = np.maximum(0.,1.-errors/cut).mean()
    ordered = np.sort(errors[errors<cut])
    if len(ordered)==0:
        return float(exact*100),0.
    # Right-endpoint rule of Point2Pose, including the first rank of ties.
    ranks = np.arange(1,len(ordered)+1,dtype=float)/len(errors)
    reference = np.diff(np.r_[0.,ordered,cut]) @ np.r_[ranks,ranks[-1]]/cut
    return float(exact*100),float(reference*100)


def stats(ids,errors):
    add,adds,trans,rot,turn = errors.T
    a,b = auc(add)
    c,d = auc(adds)
    pct = lambda x: float(x.mean()*100)
    gaps = np.where(np.diff(ids)>=6)[0]+1
    returns = [pct(adds[j:j+10]<.02) for j in gaps if j+10<=len(ids)]
    pairs = np.where(np.diff(ids)==1)[0]+1
    return dict(N=len(ids),missed=int(np.sum(~np.isfinite(add))),returns=returns,
                adds=c,add=a,ref_adds=d,ref_add=b,adds20=pct(adds<.02),
                pose5=pct((rot<5)&(trans<.05)),rot10=pct(rot<10),trans20=pct(trans<.02),
                turn10=pct(turn[pairs]<10),turn_pairs=len(pairs))


def errors_for(verts,ids,gt,pred):
    def transform(pose):
        return verts @ pose[:3,:3].T + pose[:3,3]
    assert ids[0]==0
    offset = np.linalg.inv(pred[0]) @ gt[0]
    est = pred[ids] @ offset
    out = np.full((len(ids),5),np.inf)
    prev = None
    for j,(p,g) in enumerate(zip(est,gt)):
        if not np.isfinite(p).all() or np.linalg.det(p[:3,:3])<.99:
            prev = None
            continue
        pp,gg = transform(p),transform(g)
        out[j,0] = np.linalg.norm(gg-pp,axis=1).mean()
        out[j,1] = cKDTree(pp).query(gg,workers=1)[0].mean()
        out[j,2] = np.linalg.norm(g[:3,3]-p[:3,3])
        a,b = Rotation.from_matrix(p[:3,:3]),Rotation.from_matrix(g[:3,:3])
        out[j,3] = np.degrees((a*b.inv()).magnitude())
        if prev is not None and ids[j]-ids[j-1]==1:
            da,db = a*prev[0].inv(),b*prev[1].inv()
            out[j,4] = np.degrees((da*db.inv()).magnitude())
        prev = a,b
    return out


def worker(item):
    key,name,idx,pts,ids,gt,pred,dest = item
    errors = errors_for(pts,ids,gt,pred)
    path = dest/f"{key}__{idx}.npz"
    np.savez_compressed(path,ids=ids,err=errors)
    return key,dict(instance=name,vertices=len(pts),err_sha=digest(path),**stats(ids,errors))


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def paired(diffs):
    x = np.asarray(diffs,dtype=float)
    assert x.shape==(11,) and np.isfinite(x).all()
    rng = np.random.default_rng(7130)
    ci = np.quantile(x[rng.integers(0,len(x),(20000,len(x)))].mean(1),[.025,.975])
    p = (np.abs(np.array(list(product([-1.,1.],repeat=len(x))))@x)>=abs(x.sum())-1e-10).mean()
    return dict(pp=float(x.mean()),ci=ci.tolist(),p=float(p),positive=int((x>0).sum()))


def analyze(rows,names):
    result = {}
    for mode in ("provided","causal"):
        summary = {}
        for method in ("surfel","p2p"):
            subset = [rows[f"{name}__{mode}__{method}"] for name in names]
            objs = [o for r in subset for o in r["objects"]]
            assert len(objs)==19
            per = {key:[float(np.mean([o[key] for o in r["objects"]])) for r in subset] for key in METRICS}
            reentry = [d for o in objs for d in o["returns"]]
            summary[method] = dict(N=sum(o["N"] for o in objs),missed=sum(o["missed"] for o in objs),
                per_sequence=per,sequence={m:float(np.mean(v)) for m,v in per.items()},
                instance={m:float(np.mean([o[m] for o in objs])) for m in METRICS},
                gaps=len(reentry),rate_after_gap=float(np.mean(reentry)) if reentry else None,
                pose_ms=float(np.average([r['mean_ms'] for r in subset],weights=[r['frames']-1 for r in subset])),
                plus_mask_ms=float(np.average([r['plus_ms'] for r in subset],weights=[r['frames']-1 for r in subset])))
        summary["paired"] = {m:paired(np.subtract(summary["surfel"]["per_sequence"][m],
                                summary["p2p"]["per_sequence"][m])) for m in METRICS}
        result[mode] = summary
    return result


def evaluate(inputs,folder,dest,jobs):
    from benchmarks.paired_compute import suite,write_once
    cfg = read(folder/"run.json")
    assert cfg["generator"]==digest(inputs/"generator.json") and not cfg["smoke"]
    method = cfg["method"]
    result = {}
    dest.mkdir(exist_ok=True,parents=True)
    names = list(suite.YMT_SEQS)
    with ProcessPoolExecutor(jobs,mp_context=mp.get_context("spawn")) as pool:
        futures = []
        for name in names:
            seq = suite.YCBMultiTrackSequence(f"{suite.ROOT_YMT}/{name}",suite.ROOT_MODELS)
            meta = read(inputs/f"{name}.json")
            assert meta["objects"]==list(seq.objects) and seq.num_frames==meta["N"]
            for mode in ("provided","causal"):
                stem = f"{name}__{mode}"
                key = stem+"__"+method
                note = read(folder/(stem+".json"))
                archive = folder/(stem+".npz")
                assert (note["inputs"]==meta[mode] and note["method"]==method and note["objects"]==seq.objects
                        and note["mode"]==mode and note["archive"]==digest(archive))
                with np.load(archive,allow_pickle=False) as f:
                    poses,times = f["poses"],f["ms"][1:]
                assert poses.shape==(seq.num_frames,len(seq.objects),4,4) and len(times)==seq.num_frames-1
                both = times+(np.asarray(meta["ms"][1:]) if mode=="causal" else 0.)
                result[key] = dict(inputs=note["inputs"],pred=note["archive"],frames=seq.num_frames,
                    first_ms=note["first_ms"],mean_ms=float(times.mean()),p95_ms=float(np.percentile(times,95)),
                    plus_ms=float(both.mean()),plus_p95_ms=float(np.percentile(both,95)),objects=[])
                for index,obj in enumerate(seq.objects):
                    ids = np.flatnonzero(seq.observable[obj])
                    gt = np.asarray([seq.get_gt_pose(i,obj) for i in ids],np.float64)
                    pts = np.ascontiguousarray(seq.model_pts[obj],np.float64)
                    futures.append(pool.submit(worker,(key,obj,index,pts,ids,gt,poses[:,index],dest)))
        for future in futures:
            key,row = future.result()
            print(key,row['instance'],round(row['adds'],3),flush=True)
            result[key]['objects'].append(row)
    write_once(dest/(method+".json"),dict(run=cfg,eval=digest(__file__),names=names,rows=result))


def combine(root):
    from benchmarks.paired_compute import write_once
    a,b = [read(root/(method+".json")) for method in ("surfel","p2p")]
    assert a["names"]==b["names"] and a["eval"]==b["eval"]==digest(__file__)
    assert a["run"]["generator"]==b["run"]["generator"]
    rows = a["rows"]|b["rows"]
    assert len(rows)==44
    for name in a["names"]:
        for mode in ("provided","causal"):
            x,y = [rows[f"{name}__{mode}__{m}"] for m in ("surfel","p2p")]
            assert x["inputs"]==y["inputs"] and x["frames"]==y["frames"]
            assert [(o["instance"],o["N"]) for o in x["objects"]]==[(o["instance"],o["N"]) for o in y["objects"]]
    report = dict(names=a["names"],results=analyze(rows,a["names"]))
    write_once(root/"summary.json",report)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inputs",type=Path)
    p.add_argument("--predictions",type=Path)
    p.add_argument("--dest",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=8)
    args = p.parse_args()
    if args.predictions:
        evaluate(args.inputs,args.predictions,args.dest,args.jobs)
    else:
        combine(args.dest)
