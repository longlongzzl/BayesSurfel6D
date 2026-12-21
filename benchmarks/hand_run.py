"""Streaming hand-held RGB-D input. Only calibration and the archived first prompt are read."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json

import cv2
import numpy as np

from benchmarks.transfer_eoat import freeze
from benchmarks.matched_pose import digest
from benchmarks.matched_masks import write_once
from benchmarks.tile_trials import suite
from benchmarks import matched_complete
from benchmarks.relock_online import replay, FIELDS


class Hand:
    def __init__(self,folder,name):
        note = json.loads((folder/(name+".json")).read_text())
        p = folder/(name+".npz")
        if digest(p)!=note["sha256"]:
            raise ValueError("changed first observation")
        with np.load(p,allow_pickle=False) as a:
            assert set(a.files)=={"first","K"}
            self.first = a["first"]
            self.K = a["K"]
        self.root = Path(suite.ROOT_HO3D)/name
        self.files = sorted((self.root/"rgb").glob("*"+note["rgb_ext"]))
        self.num_frames = len(self.files)
        self.objects = [name]
        assert self.num_frames==note["N"] and len(set(self.files))==self.num_frames

    def frame(self,i):
        p = self.files[i]
        rgb = cv2.cvtColor(cv2.imread(str(p),1),cv2.COLOR_BGR2RGB)
        bgr = cv2.imread(str(self.root/"depth"/(p.stem+".png")),1)
        z = (bgr[:,:,2].astype(np.float32)+256.*bgr[:,:,1].astype(np.float32))*.00012498664727900177
        z[(z<.10)|(z>3.)] = 0.
        if rgb.shape[:2]!=z.shape or z.shape!=self.first.shape:
            raise ValueError("unaligned hand camera")
        return rgb,z

    def get_mask(self,i,name):
        if i!=0 or name!=self.objects[0]:
            raise ValueError("only the first observed silhouette is available")
        return self.first.copy()


def run(folder,stage,shards,rank):
    cv2.setNumThreads(1)
    inputs,primary,overlay = [folder/d for d in ("inputs","v18","v21")]
    for p in [inputs,primary,overlay]:
        p.mkdir(parents=True,exist_ok=True)
    if stage=="primary":
        models = dict(xfeat=suite.GPUXFeatAnchor.get(device="cuda"),
                      roma=suite.FastRoMaV15.get(res=336,device="cuda"),
                      sam_model=suite.get_shared_fast_sam2(image_size=512,device="cuda"))
        opt = SimpleNamespace(inputs=inputs,out=primary,key=0,limit=None)
        write_once(folder/"primary.json",dict(names=list(suite.HO3D_SEQS),
             source=digest(__file__),code=suite.code_hashes(),operator=digest(matched_complete.__file__),
             protocol="Frame 0 external mask. New causal SAM2.1 tiny. RGB and metric depth only."))
    else:
        from benchmarks import relock_online
        write_once(overlay/f"shard_{rank}.json",dict(source=digest(__file__),
              overlay=digest(relock_online.__file__),fields=FIELDS,rank=rank,shards=shards))
    for name in suite.HO3D_SEQS[rank::shards]:
        seq = Hand(folder/"prompts",name)
        if stage=="primary":
            freeze(inputs,name,seq,models["sam_model"])
            matched_complete.run(seq,name,"causal",opt,models)
        else:
            replay(seq,inputs,overlay,name,"causal",primary)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",choices=["primary","replay"],required=True)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--rank",type=int,default=0)
    args = p.parse_args()
    run(args.out,args.stage,args.shards,args.rank)
