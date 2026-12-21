"""Matched full-rate RGB-D crops in physically separate preparation and query archives.

Public stream() defaults to the strictly later archive. The fitting code reads
only training images. Cross-check every overlapping crop against V45.
"""
from pathlib import Path
import argparse,json,os
from types import SimpleNamespace
import cv2
import numpy as np
from benchmarks import array_trials as trial,registered_trials as raw,patch_capture
from benchmarks.matched_pose import digest
from benchmarks.matched_masks import write_once

STEP=32


def directory(root,prefix):
    return root/("motion48_fit" if prefix else "motion48_query")


def pack(root,g,j,src,observations,prefix):
    name=src["input"]["names"][j]
    folder=directory(root,prefix)/name
    folder.mkdir(parents=True,exist_ok=True)
    note=folder/"info.json"
    seq,read,token=raw.source(root,"hand",name)
    a,b,p,q,v,stamp=raw.streams(root,"hand",name)
    legacy={o["frame"]:o for o in observations}
    assert token==stamp["inputs"] and q["poses"].shape==(seq.num_frames,1,4,4)
    start_id,n=(0,trial.SPLIT) if prefix else (trial.SPLIT,seq.num_frames)
    info=dict(input=stamp["location"],masks=token,n=n,parent=src["hash"],
              camera=j,reader=digest(__file__),base=digest(patch_capture.__file__),start=start_id)
    if note.is_file():
        check=json.loads(note.read_text())
        assert check["info"]==info and all(digest(folder/item["file"])==item["hash"] for item in check["items"])
        return
    parts=[]
    valid=0
    for start in range(start_id,n,STEP):
        batch=[]
        for i in range(start,min(start+STEP,n)):
            mask=read(i)[0]>0
            rgb,z=seq.frame(i)
            pose=q["poses"][i,0]
            ok=bool(np.sum(mask&(z>.05))>=64)
            if not mask.any():
                # Keep the timestamp and baseline even if no foreground is available.
                mask=mask.copy()
                mask[z.shape[0]//2,z.shape[1]//2]=True
            cached=SimpleNamespace(frame=i,mask=mask,z=z,pose=pose,anchor=not i,coverage=0.)
            o=patch_capture.crop(cached,rgb,seq.K,padding=28)
            if not ok:
                o["mask"].fill(0)
            valid+=int(ok)
            o.update(readable=ok,previously_used=i in legacy)
            if i in legacy:
                u=legacy[i]
                x,y=np.subtract(u["offset"],o["offset"])
                h,w=u["z"].shape
                for k in ("rgb","z","mask"):
                    assert np.array_equal(u[k],o[k][y:y+h,x:x+w],equal_nan=True)
            batch.append(o)
        dst=folder/(str(start)+".npz")
        patch_capture.pack(batch,dst)
        parts.append(dict(start=start,file=dst.name,n=len(batch),hash=digest(dst)))
    write_once(note,dict(info=info,items=parts,readable=valid))
    print(g,name,start_id,n-start_id,valid,flush=True)


def records(root,src,prefix=False):
    paths=[]
    records=[]
    for i,name in enumerate(src["input"]["names"]):
        folder=directory(root,prefix)/name
        doc=json.loads((folder/"info.json").read_text())
        info=doc["info"]
        assert (info["reader"]==digest(__file__) and info["base"]==digest(patch_capture.__file__)
                and info["camera"]==i and info["parent"]==src["hash"] and info["start"]==(0 if prefix else trial.SPLIT))
        if (info["n"]<=info["start"] or prefix and info["n"]!=trial.SPLIT
                or not doc["items"] or doc["items"][-1]["start"]+doc["items"][-1]["n"]!=info["n"]):
            raise ValueError("invalid recording bounds")
        for k,row in enumerate(doc["items"]):
            first=info["start"]+k*STEP
            if row["start"]!=first or row["file"]!=str(first)+".npz" or row["n"]!=min(STEP,info["n"]-first):
                raise ValueError("invalid recording manifest")
        paths.append(folder)
        records.append(doc)
    if len(set(r["info"]["n"] for r in records))!=1:
        raise ValueError("asynchronous recording")
    return paths,records


def read(folder,record):
    path=folder/record["file"]
    if digest(path)!=record["hash"]:
        raise ValueError("changed RGB-D record")
    with np.load(path,allow_pickle=False) as z:
        data=dict(z)
    offset=0
    sizes=data.pop("size")
    assert len(sizes)==record["n"]
    for j,(h,w) in enumerate(sizes):
        item={k:a[j] for k,a in data.items() if k not in ("rgb","z","mask")}
        for c in ("rgb","z","mask"):
            view=data[c][offset:offset+h*w]
            item[c]=view.reshape(h,w,3) if c=="rgb" else view.reshape(h,w)
        offset+=h*w
        if item["frame"]!=record["start"]+j:
            raise ValueError("invalid order")
        yield item
    assert offset==len(data["z"])==len(data["mask"])==len(data["rgb"])


def stream(root,src,prefix=False):
    paths,notes=records(root,src,prefix)
    index=notes[0]["info"]["start"]
    for records_at_t in zip(*(r["items"] for r in notes),strict=True):
        for images in zip(*(read(p,q) for p,q in zip(paths,records_at_t)),strict=True):
            if any(o["frame"]!=index for o in images):
                raise ValueError("misaligned views")
            yield index,images
            index+=1
    assert index==notes[0]["info"]["n"]


def receipts(root,src,prefix=False):
    paths,_=records(root,src,prefix)
    return [digest(p/"info.json") for p in paths]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--group",choices=trial.GROUPS,required=True)
    p.add_argument("--prefix",action="store_true")
    args=p.parse_args()
    cv2.setNumThreads(1)
    root=Path(os.environ["SP"])
    seq,d,src=trial.load(root,args.group)
    for j,o in enumerate(seq):
        pack(root,args.group,j,src,o,args.prefix)
    count=sum(1 for _ in stream(root,src,args.prefix))
    print(args.group,count)
