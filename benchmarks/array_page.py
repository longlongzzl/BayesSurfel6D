"""Build private file:// inspection data, with cross-checks of raw atlas provenance."""
from pathlib import Path
from base64 import b64encode
import argparse,json,os
import cv2
import numpy as np
from benchmarks import array_scenes as scenes,array_repair as repair
from benchmarks.matched_pose import digest


def encode(data):
    return b64encode(np.ascontiguousarray(data).tobytes()).decode("ascii")


def geometry(m,origin):
    q=np.rint((m["p"]-origin)*40000)
    assert np.max(abs(q))<32768 and 0<=m["faces"].min() and m["faces"].max()<len(q)
    wide=len(q)>65535
    return dict(vertices=encode(q.astype("<i2")),wide=wide,n=len(m["faces"]),
                faces=encode(m["faces"].astype("<u4" if wide else "<u2")))


def png(rgb):
    ok,buf=cv2.imencode(".png",rgb[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,3])
    assert ok
    return buf


def texture(asset,g,m,items,names):
    pic=m["picture"]
    uv=m["uv"]
    assert (uv>=0).all() and (uv<np.array(pic.shape[1::-1])-1).all() and np.max(uv*16)<65535
    assert len(items)<32768 and m["frame"].min()>=-1 and m["frame"].max()<len(items)
    # Rebuild the exact source layout. Check positions against native projection and raw RGB.
    group=m["sources"]
    cols=int(np.ceil(len(group)**.5))
    h,w=np.max([items[k].z.shape for k in group],axis=0)+12
    assert pic.shape[:2]==(h*((len(group)+cols-1)//cols),w*cols)
    folder=asset/"samples"/g
    folder.mkdir(parents=True,exist_ok=True)
    views={}
    for k,idx in enumerate(group.tolist()):
        sel=m["frame"]==idx
        if not sel.any():
            continue
        o=items[idx]
        y,x=(k//cols)*h+6,(k%cols)*w+6
        H,W=o.z.shape
        assert o.epoch<1080 and not o.epoch%12
        r=m["measured"][y:y+H,x:x+W]
        assert np.array_equal(r[o.mask],o.rgb[o.mask])
        p=m["p"][m["faces"][sel]]
        q=(p@o.pose[:3,:3].T+o.pose[:3,3])@o.K.T
        screen=np.clip(q[:,:,:2]/np.maximum(.05,q[:,:,2:]),0.,[W-1,H-1])
        assert np.abs(uv[sel]-[x,y]-screen).max()<.002
        path=folder/(str(idx)+".png")
        path.write_bytes(png(o.rgb).tobytes())
        views[idx]=[int(x),int(y),int(W),int(H),names[int(o.sensor)],int(o.epoch)]
    assert set(m["frame"][m["frame"]>=0].tolist())==set(views)
    return dict(chart=encode(png(pic)),views=views,uv=encode(np.rint(uv*16).astype("<u2")),
                source=encode(m["frame"].astype("<i2")),support=encode(repair.paint.classes(m)))


def save(asset,g,k,content):
    path=asset/(g+"-"+k+".js")
    s=json.dumps(content,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    path.write_text("window.arrayArchive."+g+"_"+k+"="+s+";\n")
    print(g,k,path.stat().st_size,digest(path))


def run(root,asset,g):
    m,C,first,src,info,a,d,proof=scenes.panels.load(root,asset,g)
    n=len(d["frame"])
    assert np.array_equal(d["frame"],np.arange(n)+1080)
    movie=asset/(g+"-review.mp4")
    cut=json.loads(movie.with_suffix(".json").read_text())
    assert digest(movie)==cut["sha"] and cut["source"]==proof["hash"]
    cameras=scenes.view_metrics(g,info,d)
    for camera in cameras:
        frames=scenes.panels.verify(asset,camera["name"])
        assert frames["meta"]["source"]==proof["hash"] and len(frames["outlines"])==n
        camera.update(outlines=frames["outlines"],size=frames["meta"]["size"],box=frames["meta"]["crop"])
    before,metrics=scenes.compare(root,g,m,src)
    timeline=dict(name=scenes.panels.NAMES[g],cameras=cameras,first=1080,n=n,
                  metrics=metrics,state=d["state"].tolist(),votes=(d["votes"]>0).astype(int).tolist(),
                  excerpt=scenes.highlight(cameras),duration=round(cut["n"]/scenes.FPS))
    save(asset,g,"view",timeline)
    _,doc,_,groups,times,cams,poses,_=repair.load(root,asset,g)
    items=repair.images(groups,cams,poses)
    assert np.array_equal(C,cams) and len(items)==metrics["images"]
    left=geometry(before,m["origin"])
    left["rgb"]=encode(np.full(before["p"].shape,150,np.uint8))
    right=geometry(m,m["origin"])
    right.update(texture(asset,g,m,items,info["names"]))
    radius=max(np.linalg.norm(b["p"]-m["origin"],axis=1).max() for b in (before,m))
    save(asset,g,"mesh",dict(left=left,right=right,width=round(1740*radius,3)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--group",choices=list(scenes.panels.NAMES),required=True)
    args=p.parse_args()
    cv2.setNumThreads(1)
    run(Path(os.environ["SP"]),Path(os.environ["REPLAY"])/"real/array",args.group)
