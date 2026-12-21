"""Run an RGB-D tracker without loading any evaluation poses or meshes."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import cv2
import numpy as np
import torch

SEED = 7119


class RGBD:
    def __init__(self, seq_dir):
        self.seq_dir = Path(seq_dir)
        self.K = np.loadtxt(self.seq_dir/"cam_K.txt",dtype=np.float32).reshape(3,3)
        self.frame_ids = [p.stem for p in sorted((self.seq_dir/"rgb").glob("*.png"))]
        self.objects = sorted(p.name for p in (self.seq_dir/"masks").iterdir() if p.is_dir())
        self.num_frames = len(self.frame_ids)

    def get_mask(self,i,obj):
        from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
        return YCBMultiTrackSequence.get_mask(self,i,obj)

    def frame(self,i):
        from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
        return YCBMultiTrackSequence.get_rgb(self,i),YCBMultiTrackSequence.get_depth(self,i)


class Surfel:
    def __init__(self,k,K,h,w,models):
        from benchmarks.paired_compute import suite
        cfg = suite.V15Config(sync_events=True, use_event_sam2=True)
        self.trk = suite.BayesSurfelV15Tracker(K,h,w,K_obj=k,cfg=cfg,**models)

    def step(self,i,rgb,depth,masks):
        if i==0:
            ok = [self.trk.initialize_object(m,rgb,depth,mask,frame_id=i,init_sam2=False)
                  for m,mask in enumerate(masks)]
            if not all(ok):
                raise ValueError("object initialization failed")
            return np.broadcast_to(np.eye(4),(len(masks),4,4)).copy()
        poses,_ = self.trk.step(rgb,depth,masks_u8=list(masks))
        return np.stack(poses)

    def close(self):
        self.trk.close()


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def run(seq,name,mode,args,models):
    from benchmarks.matched_masks import load_masks,add_array,write_once
    out = args.out
    dst = out/f"{name}__{mode}.json"
    read,meta = load_masks(seq,name,args.inputs,mode)
    if dst.is_file():
        prev = json.loads(dst.read_text())
        assert prev['inputs']==meta[mode] and prev['archive']==digest(dst.with_suffix(".npz"))
        return
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    h = sha256()
    add_array(h,seq.K)
    size = meta['N']
    if not args.smoke:
        assert size==seq.num_frames
    k,height,width = meta['shape']
    if args.method=="surfel":
        engine = Surfel(k,seq.K.copy(),height,width,models)
    else:
        from benchmarks.point2pose_runtime import PointToPose
        engine = PointToPose(k,seq.K.copy(),args.deps,args.work)
    times,poses = [],[]
    try:
        for i in range(size):
            rgb,depth = seq.frame(i)
            masks = read(i)
            for a in (rgb,depth,masks):
                add_array(h,a)
            torch.cuda.synchronize()
            start = perf_counter()
            result = engine.step(i,rgb,depth,masks)
            torch.cuda.synchronize()
            times.append((perf_counter()-start)*1e3)
            estimate = np.array(result,dtype=np.float64,copy=True)
            if estimate.shape!=(k,4,4):
                raise ValueError(estimate.shape)
            poses.append(estimate)
            if (i+1)%500==0:
                print(name,mode,i+1,flush=True)
    finally:
        engine.close()
    if h.hexdigest()!=meta[mode]:
        raise ValueError(f"image stream mismatch, {name} {mode}")
    finite = np.isfinite(poses).all(axis=(-2,-1))
    if not finite[0].all():
        raise ValueError("no first-frame estimate for alignment")
    tmp = dst.with_suffix(".part.npz")
    np.savez_compressed(tmp, poses=np.stack(poses), ms=np.asarray(times))
    file = dst.with_suffix(".npz")
    tmp.replace(file)
    row = dict(method=args.method,name=name,mode=mode,objects=seq.objects,N=size,
               inputs=h.hexdigest(),archive=digest(file),bad_frames=(~finite).sum(0).tolist(),
               first_ms=times[0],mean_ms=float(np.mean(times[1:])),p95_ms=float(np.percentile(times[1:],95)))
    write_once(dst,row)
    print(name,mode,size,round(row['mean_ms'],3),round(row['p95_ms'],3),flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--method",choices=("surfel","p2p"),required=True)
    p.add_argument("--modes",choices=("provided","causal"),nargs="+",default=["provided","causal"])
    p.add_argument("--sequences",nargs="+")
    p.add_argument("--deps",type=Path)
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    args.work = (args.out/"tmp").resolve()
    args.work.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    manifest = dict(torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,
        opencv=cv2.__version__,gpu=torch.cuda.get_device_name(),seed=SEED,
        smoke=args.smoke,driver=digest(__file__),generator=digest(args.inputs/"generator.json"))
    models = {}
    if args.method=="p2p":
        from benchmarks.point2pose_runtime import fingerprints
        manifest.update(fingerprints(args.deps))
    from benchmarks.paired_compute import suite,write_once
    names = args.sequences or suite.YMT_SEQS
    assert set(names).issubset(suite.YMT_SEQS)
    if args.method=="surfel":
        manifest.update(sources=suite.code_hashes())
        models = dict(xfeat=suite.GPUXFeatAnchor.get(device="cuda"),
            roma=suite.FastRoMaV15.get(res=336,device="cuda"),
            sam_model=suite.get_shared_fast_sam2(image_size=512,device="cuda"))
    write_once(args.out/"run.json",dict(method=args.method,**manifest))
    for ix,name in enumerate(names):
        seq = RGBD(Path(suite.ROOT_YMT)/name)
        for mode in args.modes[::(-1 if ix%2 else 1)]:
            run(seq,name,mode,args,models)


if __name__=="__main__":
    main()
