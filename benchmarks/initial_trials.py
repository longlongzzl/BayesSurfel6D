"""Metric initialization from first depth and mask. Compose without reference alignment."""
from pathlib import Path
import argparse
from hashlib import sha256
from time import perf_counter

import cv2
import numpy as np

from metric_init import support
from benchmarks.alignment_trials import verified
from benchmarks.matched_pose import RGBD,digest
from benchmarks.matched_masks import add_array,load_masks,write_once
from benchmarks.tile_trials import suite,write_npz


def run(base,out,name):
    key=name+"__causal"
    seq=RGBD(Path(suite.ROOT_YMT)/name)
    read,meta=load_masks(seq,name,base/"ym_inputs","causal")
    first=read(0)
    rgb,d=seq.frame(0)
    h=sha256()
    for x in (seq.K,d,first):
        add_array(h,x)
    token=meta["causal"]
    archive=verified(base/"ym_v20",key,token)
    times=[]
    for _ in range(3):
        t=perf_counter()
        measurements=support.localize(d,seq.K,first)
        times.append(1000*(perf_counter()-t))
    if any(p is None for p in measurements):
        raise ValueError("unsupported initial surface, stop instead of dropping this scene")
    summary=[]
    tracks=[]
    for j,m in enumerate(measurements):
        row=dict(samples=m.points,observable_axis=m.axis,flags=m.flags,
                 cap=bool(m.cap_used),support_fraction=m.plane_inliers,plane=m.plane.tolist(),
                 support_gap=m.support_gap,pose=m.pose.tolist(),median=m.raw_median.tolist(),
                 visible_span=m.observed_span.tolist(),supported=m.reliable_support)
        summary.append(row)
        T=archive["poses"][:,j]
        estimate=support.track_center(m,T)
        naive=T[:,:3,:3]@m.raw_median+T[:,:3,3]
        tracks.append(np.stack([naive,estimate],1))
    path=out/(key+".npz")
    data=np.stack(tracks,1)
    assert data.shape==(seq.num_frames,len(seq.objects),2,3) and np.isfinite(data).all()
    write_npz(path,centers=data)
    write_once(path.with_suffix(".json"),dict(first=h.hexdigest(),inputs=token,archive=digest(path),
        runner=digest(__file__),source=digest(support.__file__),relative=digest(base/"ym_v20"/path.name),
        timing_ms=times,items=summary))
    print(name,len(summary),round(float(np.median(times)),2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    for name in suite.YMT_SEQS:
        run(a.base,a.out,name)
