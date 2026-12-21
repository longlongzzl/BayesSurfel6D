"""Sensor and pose ablations with identical times and depth crops wherever applicable."""
import argparse,json,os
from pathlib import Path
import cv2
import numpy as np
from benchmarks import array_surface as surface
from benchmarks.matched_pose import digest
from benchmarks.matched_masks import write_once
from benchmarks.tile_trials import write_npz


MODES=("single","single_joint","interleaved","independent")


def observations(seq,data,mode):
    cams=np.linalg.inv(data["cameras"])
    for k,(i,group) in enumerate(surface.trial.exposures(seq)):
        if i>=surface.trial.SPLIT:
            break
        assert i==data["frame"][k]
        available=np.flatnonzero(data["available"][k])
        assert np.array_equal(available,[j for j,o in enumerate(group) if o is not None])
        if mode in ("single","single_joint"):
            available=available[available==0]
        if mode=="interleaved":
            available=[available[k%len(available)]]
        for j in available:
            T=(group[j]["pose"]@cams[j] if mode in ("single","independent")
               else cams[j]@data["pose"][k])
            yield surface.field.observed(group[j],T,j)


def paths(root,g,mode):
    folder=root/"array_controls46"
    folder.mkdir(exist_ok=True)
    path=folder/(g+"_"+mode+".npz")
    return path,path.with_suffix(".json")


def signature():
    return surface.signature()+[digest(__file__)]


def load(root,g,mode,parent):
    path,note=paths(root,g,mode)
    doc=json.loads(note.read_text())
    assert doc["input"]==parent["hash"] and doc["code"]==signature() and doc["mode"]==mode
    if "abstain" in doc:
        return None,doc
    assert digest(path)==doc["hash"]
    with np.load(path,allow_pickle=False) as d:
        return dict(d),doc


def run(root,g):
    seq,data,parent=surface.trial.load(root,g)
    for mode in MODES:
        path,note=paths(root,g,mode)
        if note.exists():
            load(root,g,mode,parent)
            continue
        items=list(observations(seq,data,mode))
        record=dict(input=parent["hash"],mode=mode,code=signature(),images=len(items),
                    times=len(set(o.epoch for o in items)))
        try:
            shapes=surface.compute(items)
        except ValueError as exc:
            if str(exc) not in ("object reaches the edge of its capture volume",
                    "excessive reconstruction domain","no persistent object","unsupported object"):
                raise
            write_once(note,dict(**record,abstain=str(exc)))
            print(g,mode,"declined",exc,flush=True)
            continue
        out=surface.surface(shapes)
        write_npz(path,**out)
        write_once(note,dict(**record,hash=digest(path)))
        print(g,mode,len(items),len(out["faces"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--group",choices=surface.trial.GROUPS,required=True)
    args=p.parse_args()
    cv2.setNumThreads(1)
    run(Path(os.environ["SP"]),args.group)
