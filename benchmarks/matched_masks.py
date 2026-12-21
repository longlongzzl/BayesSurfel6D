"""Causal frame-zero-only SAM 2 inputs, with a separate matching-mask condition."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmarks.paired_compute import suite, write_once
from bayessurfel_v15.fast_sam2 import FastBatchedSAM2V15

SEED = 67331


def add_array(h, array):
    a = np.ascontiguousarray(array)
    h.update(str((a.dtype.str, a.shape)).encode())
    h.update(a.tobytes())


def supplied(seq, i):
    return np.stack([np.asarray(seq.get_mask(i,o)>0, np.uint8) for o in seq.objects])


def causal_stream(prompt, images, model):
    """No dataset, path, pose, annotation or later mask is accessible here."""
    k,h,w = prompt.shape
    assert np.all(prompt.sum(axis=(1,2)) >= 120)
    sam = FastBatchedSAM2V15(k,h,w,512,model=model,device="cuda")
    for i,(rgb,depth) in enumerate(images):
        torch.cuda.synchronize()
        start = perf_counter()
        if i==0:
            # Give both methods exactly the dataset masks before SAM memory updates.
            sam.init_objects_from_masks({m:v.copy() for m,v in enumerate(prompt)},rgb,0,depth)
            masks = prompt.copy()
        else:
            d = torch.as_tensor(depth,device="cuda",dtype=torch.float32)
            a,active,_ = sam.track_batch_gpu(rgb,depth_t=d,frame_id=i,obj_ids=list(range(k)))
            if list(active)!=list(range(k)):
                raise RuntimeError(f"SAM instance omission at {i}, active={active}")
            masks = a.cpu().numpy().copy()
        torch.cuda.synchronize()
        yield masks,(perf_counter()-start)*1000


def generate(name, seq, root, model, count):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    prompt = supplied(seq,0)
    h1,h2 = sha256(),sha256()
    add_array(h1,seq.K)
    add_array(h2,seq.K)
    def images():
        for i in range(count):
            rgb,depth = seq.get_rgb(i),seq.get_depth(i)
            for h in (h1,h2):
                add_array(h,rgb)
                add_array(h,depth)
            yield rgb,depth
    bits,times,areas = [],[],[]
    for i,(mask,ms) in enumerate(causal_stream(prompt,images(),model)):
        assert mask.dtype==np.uint8 and mask.shape==prompt.shape and mask.max()<=1
        add_array(h1,mask)
        add_array(h2,supplied(seq,i))
        bits.append(np.packbits(mask,axis=-1))
        times.append(round(ms,4))
        areas.append(mask.sum((1,2)).tolist())
    assert len(bits)==count
    dst = root/(name+".npz")
    tmp = dst.with_suffix(".partial.npz")
    np.savez_compressed(tmp,bits=np.stack(bits))
    tmp.replace(dst)
    meta = dict(name=name,N=count,objects=seq.objects,shape=list(prompt.shape),seed=SEED,
                mask_weights="sam2.1_hiera_tiny@512", causal=h1.hexdigest(),provided=h2.hexdigest(),
                packed_sha=sha256(dst.read_bytes()).hexdigest(),ms=times,areas=areas)
    write_once(root/(name+".json"),meta)
    return np.mean(times[1:]),np.percentile(times[1:],95)


def load_masks(seq,name,root,mode):
    meta = json.loads((root/(name+".json")).read_text())
    assert list(seq.objects)==meta['objects']
    if mode=="causal":
        dst = root/(name+".npz")
        assert sha256(dst.read_bytes()).hexdigest()==meta["packed_sha"]
        with np.load(dst,allow_pickle=False) as f:
            masks = f['bits']
        assert len(masks)==meta['N']
    def read(i):
        if mode=="provided":
            return supplied(seq,i)
        if mode!="causal":
            raise ValueError(mode)
        return np.unpackbits(masks[i],axis=-1,count=meta["shape"][-1])
    assert np.array_equal(read(0),supplied(seq,0))
    return read,meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--sequences",nargs="+",choices=suite.YMT_SEQS,default=suite.YMT_SEQS)
    p.add_argument("--limit",type=int,default=0)
    args = p.parse_args()
    root = args.out
    root.mkdir(parents=True,exist_ok=True)
    write_once(root/"generator.json",dict(seed=SEED,limit=args.limit,torch=torch.__version__,
        driver=sha256(Path(__file__).read_bytes()).hexdigest(),source=suite.code_hashes()))
    model = suite.get_shared_fast_sam2(image_size=512,device="cuda")
    for name in args.sequences:
        seq = suite.YCBMultiTrackSequence(f"{suite.ROOT_YMT}/{name}",suite.ROOT_MODELS)
        if (root/(name+".json")).exists():
            load_masks(seq,name,root,"causal")
            continue
        n = min(args.limit or seq.num_frames,seq.num_frames)
        print(name,n,generate(name,seq,root,model,n),flush=True)


if __name__=="__main__":
    main()
