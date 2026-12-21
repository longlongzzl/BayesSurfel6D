"""Detached, local-only display of measured clouds. No reference-to-estimate alignment."""
import base64
import json
import os
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image

from benchmarks.material_report import reference,DIR
from benchmarks.matched_pose import digest,RGBD
from benchmarks.transfer_eoat import Recorded
from benchmarks.hand_run import Hand
from benchmarks.tile_trials import suite


def compact(item):
    return json.dumps(item,ensure_ascii=False,allow_nan=False,separators=(",",":"))


def read(p):
    return json.loads(p.read_text())


def picture(root,folder,group,name,j,key):
    if group=="ym":
        seq = RGBD(Path(suite.ROOT_YMT)/name)
    elif group=="eoat":
        seq = Recorded(name)
    else:
        seq = Hand(root/"hand_test/prompts",name)
    rgb,depth = seq.frame(0)
    mask = seq.get_mask(0,seq.objects[j])>0
    y,x = np.where(mask)
    w = min(min(rgb.shape[:2]),max(86,int(1.5*max(np.ptp(x),np.ptp(y)))))
    x0 = int(np.clip((int(x.min())+int(x.max())-w)//2,0,rgb.shape[1]-w))
    y0 = int(np.clip((int(y.min())+int(y.max())-w)//2,0,rgb.shape[0]-w))
    crop = rgb[y0:y0+w,x0:x0+w].copy()
    cut = mask[y0:y0+w,x0:x0+w]
    Image.fromarray(crop).save(folder/(key+".jpg"),quality=95)
    boundary = cv2.dilate(np.uint8(cut),np.ones((3,3),np.uint8))>0
    crop[~boundary] = crop[~boundary]*.4
    crop[boundary&~cut] = [50,242,192]
    Image.fromarray(crop).save(folder/(key+"-mask.jpg"),quality=95)
    return seq.objects[j]


def distances(points,tree):
    d = tree.query(points,workers=1)[0]*1000
    return (d>=5).astype(np.uint8)+(d>=20).astype(np.uint8)


def encoded(p,c,tags,center):
    n = len(p)
    v = np.rint((p-center)*10000)
    if v.shape!=(n,3) or not np.isfinite(v).all() or abs(v).max()>32767:
        raise ValueError("invalid display volume")
    data = np.empty((n,10),np.uint8)
    data[:,:6] = np.ascontiguousarray(v,"<i2").view(np.uint8).reshape(-1,6)
    data[:,6:9] = c
    data[:,9] = tags
    return base64.b64encode(data).decode("ascii")


def inputs(root,group,row):
    name = row["sequence"]
    j = row["slot"]
    folder = root/DIR[group]
    stem = name+f"__causal__{j}"
    src = folder/(stem+"_final.npz")
    assert row["manifest"]==digest(src)
    with np.load(folder/(stem+".npz")) as orig:
        blobs = {k:(orig[k+"_p"],orig[k+"_rgb"]) for k in ("first","clear","equal","verified")}
    with np.load(src) as d:
        blobs["merged"] = d["p"],d["rgb"]
        assert str(d["state"])==row["state"]
    if group!="hand":
        with np.load(folder/(stem+"_merged.npz")) as d:
            blobs["trial"] = d["p"],d["rgb"]
    ref,ids = reference(root,folder,name,j,group)
    assert len(ids)==row["nref"]
    return blobs,ref


def prepare(root,group,row,prior,track,key,folder):
    name,j = row["sequence"],row["slot"]
    title = picture(root,folder,group,name,j,key)
    sets,refs = inputs(root,group,row)
    trees = {k:cKDTree(ref) for k,ref in refs.items()}
    if prior:
        row["methods"]["trial"] = prior["methods"]["merged"]
    lo,hi = np.quantile(sets["clear"][0],[.002,.998],axis=0)
    center = (lo+hi)*.5
    data = {}
    radii = []
    for label,(p,rgb) in sets.items():
        m = row["methods"][label]
        assert len(p)==m["n"] and p.shape==rgb.shape and rgb.dtype==np.uint8
        marks = {k:distances(p,tree) for k,tree in trees.items()}
        for k,d in marks.items():
            np.testing.assert_allclose((d==0).mean()*100,m[k]["f5"][0],atol=1.e-4)
            np.testing.assert_allclose((d==2).mean()*100,m[k]["tail20"],atol=1.e-4)
        combined = marks.get("depth",0)+marks["mesh"]*4
        data[label] = encoded(p,rgb,combined,center)
        radii.append(np.linalg.norm(p-center,axis=1).max())
    if "depth" in refs:
        ref = refs["depth"]
        # Local-only held observations. Render coverage w.r.t. either of the two main maps.
        clear = distances(ref,cKDTree(sets["clear"][0]))
        merged = distances(ref,cKDTree(sets["merged"][0]))
        for k,d in (("clear",clear),("merged",merged)):
            np.testing.assert_allclose((d==0).mean()*100,row["methods"][k]["depth"]["f5"][1],atol=1.e-4)
        data["depth"] = encoded(ref,[66,134,153],clear+merged*4,center)
        radii.append(np.linalg.norm(ref-center,axis=1).max())
    width = float(1000*max(hi-lo))
    target = folder/(key+".js")
    target.write_text('window.acceptSurface('+compact(key)+','+compact(data)+');\n')
    keys = ["primary","originally_clear","supported_primary","new"]
    show = {k:{q:track[k].get(q) for q in ("n","bad","pass_pct")} for k in keys}
    return dict(**row,key=key,title=title,group=group,width=width,range=float(1000*max(radii)),track=show)


def main(root,source,replay):
    folder = replay/"real/fusion"
    folder.mkdir(exist_ok=True,parents=True)
    summary = {}
    items = []
    for g in DIR:
        doc = read(source/f"material_{g}.json")
        prior = read(source/f"fusion_{g}.json") if g!="hand" else None
        tracking = read(source/f"readout_{g}.json")
        for i,r in enumerate(doc["rows"]):
            key = g+str(i+1)
            def at(d):
                return next(a for a in d["rows"] if (a["sequence"],a["slot"])==(r["sequence"],r["slot"]))
            item = prepare(root,g,r,at(prior) if prior else None,at(tracking),key,folder)
            items.append(item)
            print(key,item["title"],round(item["width"]),flush=True)
        summary[g] = doc["summary"]
    assert len(items)==41
    data = compact(dict(groups=summary,items=items))
    (replay/"models/Fusion.js").write_text("window.measurements="+data+";\n")


if __name__=="__main__":
    cv2.setNumThreads(1)
    main(Path(os.environ["SP"]),Path(os.environ["VROOT"])/"evidence/perception",Path(os.environ["REPLAY"]))
