"""Decode every frame, verify timing, ordering, missing poses and reference-camera pixels."""
import os,json,argparse
from pathlib import Path
import cv2
import numpy as np
from benchmarks import array_scenes as scenes,array_movie as art
from benchmarks.matched_pose import digest
from benchmarks import array_current as current


def verify(root,asset,g):
    path=asset/(g+"-review.mp4")
    doc=json.loads(path.with_suffix(".json").read_text())
    assert digest(path)==doc["sha"] and doc["code"]==[digest(x.__file__) for x in (art,scenes,current.pack,current.frames,current)]
    m,C,src,d,proof,_=current.frames.read(root,asset.with_name("array"),g)
    for name in src["input"]["names"]:
        current.frames.check(asset,name,proof["hash"])
    assert proof["hash"]==doc["source"]
    hold=np.where(d["state"]!="joint")[0].tolist()
    stream=cv2.VideoCapture(str(path))
    assert stream.isOpened() and stream.get(cv2.CAP_PROP_FPS)==scenes.FPS
    n=doc["n"]
    diff=[]
    try:
        for i in range(n):
            ok,img=stream.read()
            assert ok and img.shape==(art.H,art.W,3)
            if i>=doc["reference"]+doc["excerpt"]:
                assert img[art.FRAME_Y:art.FRAME_Y+art.FRAME,art.X[2]:art.X[2]+art.FRAME].std()>12
                continue
            if i in hold:
                assert img[420:500,1350:1810].std()>15
            if not i%19 or i in hold or i in (doc["reference"]-1,doc["reference"]):
                j=int(i>=doc["reference"])
                k=i if j==0 else i-doc["reference"]+doc["highlight"]
                folder=scenes.panels.directory(asset,doc["cameras"][j])
                panels=cv2.imread(str(folder/(str(k)+".jpg")))
                for u,x in enumerate(np.hsplit(panels,3)):
                    if i in hold and u==2:
                        continue
                    ref=cv2.resize(x,(art.FRAME,art.FRAME),interpolation=cv2.INTER_CUBIC)
                    orig=img[art.FRAME_Y:art.FRAME_Y+art.FRAME,art.X[u]:art.X[u]+art.FRAME]
                    diff.append(np.mean(cv2.absdiff(ref,orig)))
        assert not stream.read()[0]
    finally:
        stream.release()
    print(g,n,"hold",hold,"mean/max panel MAE",np.round([np.mean(diff),max(diff)],3))
    assert max(diff)<6.


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--group",choices=list(scenes.panels.NAMES),required=True)
    args=p.parse_args()
    cv2.setNumThreads(1)
    verify(Path(os.environ["SP"]),Path(os.environ["REPLAY"])/"real/current",args.group)
