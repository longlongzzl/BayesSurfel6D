"""Reproduce the first-scene point trajectory microbenchmark, without pose labels."""
import os
from types import SimpleNamespace
from pathlib import Path
import gc
import time

import cv2
import numpy as np
import torch
from benchmarks.point2pose_runtime import configuration
from point2pose.modules.tracker.tapir_tracker import TapirTracker
from benchmarks.paired_compute import suite
from benchmarks.matched_pose import RGBD
cv2.setNumThreads(1)
root=Path(os.environ['DP'])
cfg=configuration(root,root,1)
seq=RGBD(Path(suite.ROOT_YMT)/suite.YMT_SEQS[0])
frames=[SimpleNamespace(rgb=seq.frame(i)[0],id=i) for i in range(5)]
m=seq.get_mask(0,seq.objects[0])
pts=np.stack(np.nonzero(m)[::-1],axis=1)
points=pts[np.random.default_rng(7119).choice(len(pts),size=1031,replace=False)]
res={}
for batch in (64,128,256,512,1024,1536):
 torch.manual_seed(7119)
 torch.cuda.reset_peak_memory_stats()
 cfg.tracker.params.query_chunk_size=batch
 tracker=TapirTracker(cfg.tracker.params)
 tracker.add_query_points(frames[0],points)
 out=[]
 for frame in frames[1:]:
  torch.cuda.synchronize()
  t=time.perf_counter()
  out.append(tracker.track_once(frame))
  torch.cuda.synchronize()
  print(batch,frame.id,round(time.perf_counter()-t,4),round(torch.cuda.max_memory_allocated()/1.e9,2))
 res[batch]=[np.stack(x) for x in zip(*out)]
 del tracker
 gc.collect()
 torch.cuda.empty_cache()
 if batch!=64:
  n=batch
  z=np.linalg.norm(res[64][0]-res[n][0],axis=-1)
  print(n,len(z.ravel()),'pixel abs',np.round(np.percentile(z,[50,95,99,100]),6),'visibility changes',int((res[64][2]!=res[n][2]).sum()))
