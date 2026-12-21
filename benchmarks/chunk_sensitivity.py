"""Prediction-only sensitivity on the complete shared diagnostic sequence."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.matched_score import digest,read


def compare(first,second,inputs):
    name = "005_tomato_soup_can"
    key = name+"__provided"
    meta = read(inputs/(name+".json"))
    runs = [read(d/"run.json") for d in (first,second)]
    x,y = [{k:v for k,v in cfg.items() if k not in ("source","query_chunk_size")} for cfg in runs]
    if (x!=y or x["method"]!="p2p" or x["smoke"] or x["generator"]!=digest(inputs/"generator.json") or
            runs[0].get("query_chunk_size",64)!=64 or runs[1]["query_chunk_size"]!=1024):
        raise ValueError("different integrations or input generators")
    series,records = [],[]
    for path in (first,second):
        archive = path/(key+".npz")
        rec = read(path/(key+".json"))
        if (rec["archive"]!=digest(archive) or rec["inputs"]!=meta["provided"] or
                rec["objects"]!=[name] or rec["N"]!=meta["N"] or rec["mode"]!="provided"):
            raise ValueError("changed observations")
        with np.load(archive,allow_pickle=False) as f:
            q = f["poses"]
        if q.shape!=(meta["N"],1,4,4) or not np.isfinite(q).all() or np.any(np.linalg.det(q[:,0,:3,:3])<.99):
            raise ValueError("invalid diagnostic")
        series.append(q[:,0])
        records.append(rec["archive"])
    old,new = series
    # The predicted origin is the first camera. Compare a visible surface anchor instead.
    from benchmarks.paired_compute import suite
    from benchmarks.matched_pose import RGBD
    stream = RGBD(Path(suite.ROOT_YMT)/name)
    _,depth = stream.frame(0)
    v,u = np.where((stream.get_mask(0,name)>0)&(depth>.05))
    pts = np.stack([u,v,np.ones_like(u)],axis=1)@np.linalg.inv(stream.K).T
    anchor = np.median(pts*depth[v,u,None],axis=0)
    local = np.linalg.solve(old[0],np.r_[anchor,1.])
    aligned = new@(np.linalg.inv(new[0])@old[0])
    mm = np.linalg.norm(((aligned-old)@local)[:,:3],axis=1)*1000
    deg = np.degrees((Rotation.from_matrix(aligned[:,:3,:3])*Rotation.from_matrix(old[:,:3,:3]).inv()).magnitude())
    return dict(sequence=key,frames=meta["N"],input=meta["provided"],files=records,initial_median_m=anchor.tolist(),
                quantiles=[.5,.95,1.],separation_mm=np.quantile(mm,[.5,.95,1.]).tolist(),
                relative_deg=np.quantile(deg,[.5,.95,1.]).tolist(),
                over_10mm=int((mm>10.).sum()),over_5deg=int((deg>5.).sum()))


if __name__=="__main__":
    p = ArgumentParser()
    for k in ("first","second","inputs","output"):
        p.add_argument("--"+k,type=Path,required=True)
    args = p.parse_args()
    result = compare(args.first,args.second,args.inputs)
    payload = json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.output.exists() and payload!=args.output.read_text():
        raise ValueError("diagnostic changed")
    args.output.write_text(payload)
    print(payload)
