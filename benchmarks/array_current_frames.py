"""Publish a second, matched replay without overwriting the earlier review."""
from pathlib import Path
import os,json,argparse
import numpy as np
import cv2
from benchmarks import array_reuse as run,array_scenes as scenes,array_bundle as fit
from benchmarks.matched_pose import digest

panels=scenes.panels


def roots():
    root=Path(os.environ["SP"])
    original=Path(os.environ["REPLAY"])/"real/array"
    destination=original.with_name("current")
    destination.mkdir(exist_ok=True)
    return root,original,destination


def read(root,asset,g):
    m,doc,src,groups,times,C,P,_=fit.read(root,asset,g)
    q,control,record=run.read(root,asset,g)
    scores=scenes.open_json("outline")["groups"][g]
    assert record["hash"]==scores["hash"] and np.array_equal(q["frame"],control["frame"])
    assert scenes.open_json("bundle")["groups"][g]["mesh"]["hash"]==doc["hash"]
    old=root/"localize50"/(g+"_joint.npz")
    assert digest(old)==json.loads(old.with_suffix(".json").read_text())["hash"]
    with np.load(old,allow_pickle=False) as a:
        assert np.array_equal(a["frame"],q["frame"])
        live=a["live"]
    return m,C,src,q,record,live


def check(dest,name,stamp):
    folder=panels.directory(dest,name)
    note=json.loads((folder/"index.json").read_text())
    assert note["hash"]==stamp and note["code"]==[digest(__file__),digest(panels.__file__)]
    assert len(note["images"])==note["n"]
    for k,h in enumerate(note["images"]):
        assert h==digest(folder/(str(k)+".jpg"))
    return note


def frames(root,original,dest,g,j):
    m,C,src,d,record,live=read(root,original,g)
    names=src["input"]["names"]
    name=names[j]
    reference=panels.verify(original,name)
    seq,reader,token=panels.raw.source(root,"hand",name)
    assert token==fit.repair.query.records(root,src)[1][j]["info"]["masks"]
    folder=panels.directory(dest,name)
    folder.mkdir(exist_ok=True,parents=True)
    n=len(d["frame"])
    meta=reference["meta"]
    s=meta["size"]
    box=meta["crop"]
    K=panels.cut(seq.K,box,s)
    note=folder/"index.json"
    if note.exists():
        check(dest,name,record["hash"])
        return
    T=np.linalg.inv(C[j])
    patch=panels.patch(m)
    hashes=[]
    loss=[]
    for k,t in enumerate(d["frame"]):
        old=live[k,j]@T
        new=T@d["proposal"][k]
        pic,lines=panels.draw(t,seq,reader,box,patch,K,old,new,s,d["state"][k]=="joint")
        assert lines==reference["outlines"][k]
        out=folder/(str(k)+".jpg")
        assert cv2.imwrite(str(out),pic[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,95 if j==0 else 92])
        hashes.append(digest(out))
        if k%40==0 or k==n-1:
            previous=cv2.imread(str(panels.directory(original,name)/(str(k)+".jpg")))
            image=cv2.imread(str(out))
            assert image.shape==(s,s*3,3)
            assert np.array_equal(previous[:,0:s-20],image[:,0:s-20])
            if d["state"][k]=="joint":
                assert image[:,s*2:].std()>9.
            loss.append(float(np.mean(cv2.absdiff(image,pic[:,:,::-1]))))
        if k%180==0:
            print(name,k,flush=True)
    assert max(loss)<5.
    info=dict(hash=record["hash"],n=n,images=hashes,source=digest(panels.directory(original,name)/"index.json"),
              code=[digest(__file__),digest(panels.__file__)])
    note.write_text(json.dumps(info,separators=(",",":")))
    check(dest,name,record["hash"])
    print(name,n,"checked",max(loss),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--group",choices=list(panels.NAMES),required=True)
    p.add_argument("--sensor",type=int,required=True)
    opt=p.parse_args()
    cv2.setNumThreads(1)
    frames(*roots(),opt.group,opt.sensor)
