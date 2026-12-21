"""Detached identical-pixel texture comparisons and direct seam tests of all exported glTF files."""
import argparse,json,os
from pathlib import Path
import numpy as np
import cv2
from benchmarks import array_paint as paint,atlas_report as photo
from benchmarks.matched_pose import digest


def validate(m,out):
    for mode,path in zip(paint.MODES,out):
        check=paint.surface_gltf.read(path,m["origin"])
        np.testing.assert_allclose(check["p"][check["faces"]],m["p"][m["faces"]],atol=1.e-7,rtol=0.)
        payload=paint.payload(m,mode)
        np.testing.assert_allclose(check["uv"],payload["uv"],atol=.00035,rtol=0.)
        assert np.array_equal(check["picture"],payload["picture"])
    group=paint.classes(m)
    assert np.all(m["frame"][group==3]>=0)
    missing=m["frame"]<0
    assert np.all(m["uv"][missing]==2.)
    assert np.array_equal(m["picture"][2,2],m["measured"][2,2])
    return [float(m["area"][group==i].sum()/m["area"].sum()*100.) for i in range(4)]


def seam(m):
    i,j,_,_=paint.camera_patches.graph(m["p"],m["faces"],m["centers"])
    a,b=paint.seam_color.shared(m["faces"],m["uv"],m["frame"])
    rows={}
    for k in ("local","frame"):
        valid=(m[k][i]>=0)&(m[k][j]>=0)
        segments=valid&(m[k][i]!=m[k][j])
        rows[k]=dict(count=int(segments.sum()),edges=int(valid.sum()),
                     percent=float(100.*segments.sum()/valid.sum()))
    assert len(a)==4*rows["frame"]["count"]
    for k in ("measured","balanced","picture"):
        delta=abs(paint.seam_color.sample(m[k],a)-paint.seam_color.sample(m[k],b))
        rows[k]=dict(mean=float(delta.mean()),p95=float(np.percentile(delta,95)))
    return rows


def row(root,asset,g):
    m,doc,seq,d,source=paint.load(root,asset,g)
    path,note,outputs=paint.filepaths(root,asset,g)
    areas=validate(m,outputs)
    audit=seam(m)
    held=paint.surface.views(seq,d,"pose",False)
    m["optical"]=np.zeros(len(m["faces"]),bool)
    results={}
    base=None
    for mode in ("measured","balanced","picture"):
        test=dict(m,picture=m[mode])
        data=np.vstack([photo.compare(test,vars(o),m["vertex"]) for o in held])
        if base is not None:
            assert np.array_equal(data[:,:6],base[:,:6]) and np.array_equal(data[:,7:10],base[:,7:10])
        base=data
        results[mode]=photo.report(data,True)
        r=results[mode]
        print(g,mode,len(held),np.round([r[k] for k in ["share","vertex","chart","gradient",
             "gradient_vertex","gradient_chart"]],3),flush=True)
    item=dict(input=doc["hash"],assets=doc["assets"],seam=audit,area=areas,results=results,
              measured=float(np.average(m["frame"]>=0,weights=m["area"])*100.),
              source=digest(__file__),prior=digest(photo.__file__))
    path.with_suffix(".scores").write_text(json.dumps(item,allow_nan=False))


def report(root,asset,dest):
    rows={}
    for g in paint.surface.trial.GROUPS:
        path,_,_=paint.filepaths(root,asset,g)
        m,doc,_,_,_=paint.load(root,asset,g)
        r=json.loads(path.with_suffix(".scores").read_text())
        assert r["seam"]==seam(m) and doc["assets"]==r["assets"] and r["input"]==doc["hash"]
        assert r["source"]==digest(__file__) and r["prior"]==digest(photo.__file__)
        rows[g]=r
    result=dict(groups=rows,code=paint.signature(),
          description="Means on exactly the same projected later pixels with a 5 mm foreground depth hit "
           "and known colour. Corner interpolation is the multi-view mean baseline. Measured is one source "
           "per face without gain correction. Balanced applies a low-pass offset. Picture also equalizes "
           "shared edges. No changes to geometry or UVs. RGB absolute errors on the 0-255 scale, "
           "gradient is mean absolute neighbour change and is not a fidelity score on its own.",
          areas=["no direct match","one time","two or more times without assigned chart",
                 "two or more times with assigned chart"],
          seam="Fraction of adjacent coloured face pairs assigned to different source images. "
               "Continuity samples four points per shared edge. Source selection and colour adjustment "
               "on the fitting prefix are separate from the later RGB scores.")
    (dest/"array_colour.json").write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    opt=argparse.ArgumentParser()
    opt.add_argument("--group",choices=paint.surface.trial.GROUPS)
    args=opt.parse_args()
    cv2.setNumThreads(1)
    root=Path(os.environ["SP"])
    asset=Path(os.environ["REPLAY"])/"real/array"
    if args.group:
        row(root,asset,args.group)
    else:
        report(root,asset,Path(os.environ["VROOT"])/"evidence/perception")
