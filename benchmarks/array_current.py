"""Build local files for the revised calibrated replay and its two shape controls."""
import os,json,argparse,gzip
from pathlib import Path
import cv2
import numpy as np
from benchmarks import array_page as pack,array_current_frames as frames,array_movie as movie
from benchmarks import array_scenes as scenes
from benchmarks.matched_pose import digest

NOTES={
    "AP1":"把手内侧的通孔已恢复。壶嘴附近有少量缺色，容量和内壁深度尚未验证。",
    "MPM1":"留意上下卷边与罐盖。新模型的表面 F1 提高，主视角部分帧的旋转误差仍超过 5°。",
    "SB1":"两种调整都未通过内部复核，沿用上一版。灰蓝色表示缺少贴图来源，手指下方的形状来自推断。"
}


def views(g,d,original,dest,record,src):
    _,_,_,_,info,_,saved,_=frames.panels.load(frames.roots()[0],original,g)
    assert info["names"]==src["input"]["names"] and np.array_equal(d["frame"],saved["frame"])
    cameras=scenes.view_metrics(g,info,saved)
    scores=scenes.open_json("outline")
    p=scenes.files()/"array_outline.json.gz"
    assert digest(p)==scores["trace"]
    detail=json.loads(gzip.decompress(p.read_bytes()))[g]["frames"]
    table=scores["groups"][g]
    assert record["hash"]==table["hash"]
    assert len(detail)==len(cameras)
    for j,camera in enumerate(cameras):
        name=camera["name"]
        part=detail[j]
        assert name==part["camera"]
        idx=np.asarray(part["frames"])-1080
        trace=np.array(part["values"])[:,scores["order"].index("history")]
        ok=trace[:,2]>0
        assert np.array_equal(ok,d["state"][idx]=="joint")
        e=np.asarray(camera["errors"])
        e[:,2:]=-1.
        e[idx[ok],2:]=trace[ok,:2]
        camera["errors"]=e.round(3).tolist()
        s=camera["summary"]
        s["previous"]=s["checked"]
        s["checked"]=table["cameras"][name]["history"]
        assert s["live"]["n"]==s["checked"]["n"]
        prior=frames.panels.verify(original,name)
        check=frames.check(dest,name,record["hash"])
        assert check["source"]==digest(frames.panels.directory(original,name)/"index.json")
        camera.update(outlines=prior["outlines"],size=prior["meta"]["size"],box=prior["meta"]["crop"])
    return cameras


def compare(root,g,m,src):
    previous,doc=scenes.controls.load(root,g,"independent",src)
    first=scenes.open_json("surface")["groups"][g]["rows"]["independent"]
    current=scenes.open_json("bundle")["groups"][g]["mesh"]
    assert first["input"]["hash"]==doc["hash"] and len(m["faces"])==current["after"]["stats"]["faces"]
    metrics=dict(earlier=first["mean_f5"],now=current["after"]["f5"],
                 coverage=current["after"]["stats"]["supported_area"],
                 rays=current["levels"],images=doc["images"],
                 appearance=current["appearance"],selection=current["selection"])
    return previous,metrics


def orbit(old,m,size=600):
    normals=[scenes.normals(q) for q in (old,m)]
    model=frames.panels.patch(m)
    radius=max(np.linalg.norm(v["p"]-m["origin"],axis=1).max() for v in [old,m])
    for i in range(scenes.ORBIT):
        angle=i*360./scenes.ORBIT
        K,Q=scenes.orbit(m["origin"],angle,-10.+19.*np.sin(2*np.pi*i/scenes.ORBIT),size,2.13*radius)
        yield [scenes.solid(v,x,K,Q,size) for v,x in zip([old,m],normals)]+[scenes.turn(model,K,Q,size)]


def rotate(g,old,m,stats):
    for i,pictures in enumerate(orbit(old,m)):
        out,d=movie.page(g,3,"重建结果  /  同步旋转",f"建模用 {stats['images']} 张图像      ·      水平转角 {i*2:03d}°")
        for p,x,t,c in zip(pictures,movie.X,["各路分别定位后融合","联合定位后重建","联合模型贴图"],
                           [movie.WARM,movie.TEAL,movie.INK]):
            movie.label(d,(x,122),t,25,c,True)
            movie.image(out,x,p)
        for x,v,c in zip(movie.X,[stats["earlier"],stats["now"]],[movie.WARM,movie.TEAL]):
            movie.label(d,(x,791),f"表面 F1  @ 5 mm     {v:.3f}%",25,c,True)
        movie.label(d,(movie.X[2],791),"有照片的表面积     %.2f%%"%stats["appearance"],25,movie.INK,True)
        d.line((40,834,1880,834),movie.RULE,2)
        movie.label(d,(40,886),NOTES[g],29,movie.INK,True)
        movie.label(d,(40,959),"两版几何共用前段图像，按相同角度和比例显示。表面 F1 衡量重建与参考网格在 5 毫米内的双向匹配。",23,movie.GREY)
        movie.foot(d,"参考网格仅用于评分。深度覆盖按两个或更多不同时刻的观测统计。","实测深度覆盖    %.2f%%"%stats["coverage"])
        yield out


def write_page(root,dest,g,m,src,d,cameras,old,stats,original):
    _,_,_,groups,times,C,Q,_=frames.fit.read(root,original,g)
    items=frames.fit.repair.images(groups,C,Q)
    assert len(items)==stats["images"]
    stats.update(epochs=len(times))
    timeline=dict(name=frames.panels.NAMES[g],cameras=cameras,first=1080,n=len(d["frame"]),
          metrics=stats,state=d["state"].tolist(),votes=(d["votes"]>0).astype(int).tolist(),
          excerpt=scenes.highlight(cameras),duration=round((len(d["frame"])+scenes.SPAN+scenes.ORBIT)/scenes.FPS),
          stage=d["stage"].tolist(),change=d["adjustment"].round(3).tolist())
    pack.save(dest,g,"view",timeline)
    left=pack.geometry(old,m["origin"])
    left["rgb"]=pack.encode(np.full(old["p"].shape,150,np.uint8))
    right=pack.geometry(m,m["origin"])
    right.update(pack.texture(dest,g,m,items,src["input"]["names"]))
    r=max(np.linalg.norm(b["p"]-m["origin"],axis=1).max() for b in (old,m))
    pack.save(dest,g,"mesh",dict(left=left,right=right,width=round(1740*r,3)))


def make(g):
    root,original,dest=frames.roots()
    m,C,src,d,record,_=frames.read(root,original,g)
    cameras=views(g,d,original,dest,record,src)
    old,stats=compare(root,g,m,src)
    write_page(root,dest,g,m,src,d,cameras,old,stats,original)
    ix=0
    path=dest/(g+"-review.mp4")
    total=len(d["frame"])
    start=scenes.highlight(cameras)
    with movie.movie(path,movie.W,movie.H,scenes.FPS,crf=15,threads=3) as emit:
        for phase,sequence in enumerate([movie.monitor(g,dest,cameras[0],d,1,0,total),
                movie.monitor(g,dest,cameras[1],d,2,start,scenes.SPAN),rotate(g,old,m,stats)]):
            for j,out in enumerate(sequence):
                if (phase==0 and j==total//2) or (phase>0 and j==0):
                    out.save(dest/(g+"-"+str(phase)+".jpg"),quality=94)
                emit(out)
                ix+=1
                if ix%240==0:
                    print(g,ix,flush=True)
    assert ix==total+scenes.SPAN+scenes.ORBIT
    meta=dict(n=ix,rate=scenes.FPS,cameras=[x["name"] for x in cameras[:2]],highlight=start,
              reference=total,excerpt=scenes.SPAN,rotation=scenes.ORBIT,sha=digest(path),source=record["hash"],
              code=[digest(i.__file__) for i in (movie,scenes,pack,frames)]+[digest(__file__)])
    path.with_suffix(".json").write_text(json.dumps(meta,separators=(",",":")))
    print(g,ix,path.stat().st_size,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--group",choices=list(frames.panels.NAMES),required=True)
    args=p.parse_args()
    cv2.setNumThreads(1)
    make(args.group)
