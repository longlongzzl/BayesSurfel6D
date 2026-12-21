"""Isolate calibration, cached first-mask prompts and scoring-only annotations into separate trees."""
from pathlib import Path
import json
import argparse
import numpy as np
from benchmarks.tile_trials import suite,write_npz
from benchmarks.matched_masks import write_once
from benchmarks.matched_pose import digest
from bayessurfel.ho3d_eval import HO3DSequence


def make(out,cache):
    out.mkdir(parents=True,exist_ok=True)
    ann = out/"eval_only"
    obs = out/"prompts"
    ann.mkdir(exist_ok=True)
    obs.mkdir(exist_ok=True)
    home = Path(suite.ROOT_HO3D)
    for name in suite.HO3D_SEQS:
        seq = HO3DSequence(str(home/name),suite.ROOT_MODELS)
        ids = np.flatnonzero(seq.valid_gt)
        p = cache/f"{name}_s1.npz"
        info = np.load(p,allow_pickle=False)
        h,w = int(info["H"]),int(info["W"])
        buf = info["masks_packed"]
        first = np.unpackbits(buf[0])[:h*w].reshape(h,w)
        if ids[0]!=0 or len(buf)!=seq.num_frames or first.sum()<300 or first.shape!=seq.get_depth(0).shape:
            raise ValueError(f"no matched first exposure for {name}")
        dep = np.stack([seq.gt_poses[k] for k in ids])
        write_npz(ann/(name+".npz"),ids=ids,y=dep,vertices=seq.model_pts)
        dst = obs/(name+".npz")
        write_npz(dst,K=seq.K,first=first)
        write_once(obs/(name+".json"),dict(N=seq.num_frames,sha256=digest(dst),source=digest(p),
                   rgb_ext=seq.rgb_ext,annotation_used="intrinsics only, plus existing first mask",
                   mask_origin="cached first mask extracted from s1 files, potentially GT-derived",
                   annotation_hash=digest(ann/(name+".npz"))))
        print(name,len(ids),seq.num_frames,int(first.sum()),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    args = p.parse_args()
    make(args.out,args.cache)
