"""Detached comparison of textures at identical visible surface samples."""
import argparse,json,os
from pathlib import Path
import numpy as np
import cv2
from benchmarks import atlas_trials as atlas,held_surface as held
from benchmarks.matched_masks import write_once
from benchmarks.matched_pose import digest

FIELDS=("observed","geometry","front","covered","optical","vertex","chart","pairs",
        "gradient","gradient_vertex","gradient_chart","graderr_vertex","graderr_chart")


def identity():
    return atlas.code()+[digest(held.__file__),digest(__file__)]


def bilinear(image,xy):
    x,y=np.floor(xy).astype(int).T
    h,w=image.shape[:2]
    if x.min()<0 or y.min()<0 or x.max()>=w-1 or y.max()>=h-1:
        raise ValueError("unbuffered texture")
    a,b=(xy.T-[x,y])[:,:,None]
    return ((1-a)*image[y,x]+a*image[y,x+1])*(1-b)+((1-a)*image[y+1,x]+a*image[y+1,x+1])*b


def weight(p,q):
    """Metric interpolation at a ray hit. Reject degenerate faces."""
    u,v,w=p.transpose(1,0,2)
    a=v-u
    b=w-u
    h=q-u
    dot=lambda x,y:np.einsum("ij,ij->i",x,y)
    aa,ab,bb,ah,bh=dot(a,a),dot(a,b),dot(b,b),dot(a,h),dot(b,h)
    den=aa*bb-ab*ab
    i=(bb*ah-ab*bh)/np.maximum(1.e-30,den)
    j=(aa*bh-ab*ah)/np.maximum(1.e-30,den)
    coeff=np.c_[1-i-j,i,j]
    # Float32 z-buffer tolerance envelopes the exact point. Boundary weights
    # are clamped to eliminate subpixel round-off.
    ok=(den>1.e-24)&(coeff.min(axis=1)>=-.02)
    coeff=coeff.clip(0.,1.)
    return coeff/np.maximum(1.e-20,coeff.sum(1)[:,None]),ok


def compare(m,cam,prior=None):
    z,idx=held.project(m,cam)
    valid=(cam["z"]>.05)&(cam["z"]<4.)&np.isfinite(cam["z"])&cam["mask"]
    y,x=np.where(valid&(idx>=0)&(abs(z-cam["z"])<.005))
    values=np.zeros(len(FIELDS))
    values[:2]=valid.sum(),len(y)
    if not len(y):
        return values
    k=idx[y,x]
    T=cam["pose"]
    points=m["p"][m["faces"][k]].astype(float)
    normal=np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
    center=-T[:3,3]@T[:3,:3]
    front=np.einsum("ij,ij->i",normal,points[:,0]-center)<0.
    values[2]=np.sum(front)
    q=np.stack((x,y,np.ones(len(x))),axis=1)@np.linalg.inv(cam["K"].astype(float)).T
    hit=(q*z[y,x,None]-T[:3,3])@T[:3,:3]
    coeff,ok=weight(points,hit)
    take=front&(m["frame"][k]>=0)&ok
    x,y,k=x[take],y[take],k[take]
    if not len(k):
        return values
    blend=lambda a:np.einsum("nij,ni->nj",a,coeff[take])
    texture=bilinear(m["picture"],blend(m["uv"][k]))
    values[3:5]=len(y),m["optical"][k].sum()
    if prior is not None:
        old=blend(prior[m["faces"][k]])
    else:
        old=np.zeros_like(texture)
    actual=cam["rgb"][y,x].astype(float)
    mae=lambda e:np.abs(e).sum()/3.
    values[5:7]=mae(actual-old) if prior is not None else 0.,mae(actual-texture)
    index=np.full(z.shape,-1,np.int32)
    index[y,x]=np.arange(len(x))
    for axis in (0,1):
        u=index[:-1] if axis==0 else index[:,:-1]
        v=index[1:] if axis==0 else index[:,1:]
        adjacent=(u>=0)&(v>=0)&(abs(np.diff(z,axis=axis))<.008)
        i,j=u[adjacent],v[adjacent]
        da=actual[j]-actual[i]
        db=texture[j]-texture[i]
        values[7]+=len(i)
        values[8]+=mae(da)
        values[10]+=mae(db)
        values[12]+=mae(db-da)
        if prior is not None:
            dv=old[j]-old[i]
            values[9]+=mae(dv)
            values[11]+=mae(dv-da)
    return values


def report(a,prior):
    totals=np.sum(a,axis=0)
    if min(totals[[0,2,3,7]])<=0 or not np.isfinite(totals).all():
        raise ValueError("no supported measurement")
    r=dict(zip(FIELDS,totals))
    for k in FIELDS[5:7]:
        r[k]/=r["covered"]
    for k in FIELDS[8:]:
        r[k]/=r["pairs"]
    if not prior:
        for k in ("vertex","gradient_vertex","graderr_vertex"):
            del r[k]
    r.update(appearances=int(len(a)),present=int((np.array(a)[:,3]>0).sum()),
             fraction=r["covered"]/r["front"],share=r["covered"]/r["observed"])
    return r


def check(root,folder,key,g,name,j):
    target=root/"atlas31"/(key+"-scored.json")
    models,info=atlas.read(root,folder,key)
    data,doc=atlas.trial.load(root,g,name,j)
    assert info["source"]==doc["hash"]
    assert np.array_equal(models["open"]["p"],data["p"])
    assert np.array_equal(models["open"]["faces"],data["faces"])
    hashes={k:info["outputs"][k]["mesh"] for k in models}
    if target.is_file():
        receipt=json.loads(target.read_text())
        assert receipt["code"]==identity() and receipt["inputs"]==hashes
        return receipt
    values={k:[] for k in models}
    for cam in held.cameras(root,g,name,j):
        assert not np.any(data["frames"]==cam["frame"])
        for tag,m in models.items():
            values[tag].append(compare(m,cam,data["rgb"] if tag=="open" else None))
    scores={tag:report(x,tag=="open") for tag,x in values.items()}
    r=scores["open"]
    print(key,r["appearances"],int(r["covered"]),*[round(r[k],3) for k in ("share","vertex","chart","gradient","gradient_vertex","gradient_chart")])
    payload=dict(key=key,group=g,sequence=name,slot=j,scores=scores,code=identity(),inputs=hashes)
    write_once(target,payload)
    return payload


def combine(root,dest):
    for group in ["ym","eoat"]:
        rows=[]
        for key,g,name,j in atlas.jobs(root):
            if g!=group:
                continue
            r=json.loads((root/"atlas31"/(key+"-scored.json")).read_text())
            assert (r["key"],r["group"],r["sequence"],r["slot"],r["code"])==(key,g,name,j,identity())
            rows.append(r)
        summary={}
        for k in ("open","shape"):
            values=[r["scores"][k] for r in rows if k in r["scores"]]
            means={f:np.mean([r[f] for r in values]) for f in values[0]}
            summary[k]=dict(n=len(values),views=sum(v["appearances"] for v in values),
                            covered=int(sum(v["covered"] for v in values)),macro=means)
            if k=="open":
                summary[k]["wins"]=sum(v["chart"]<v["vertex"] for v in values)
            print(group,k,summary[k])
        write_once(dest/f"atlas_{group}.json",dict(code=identity(),records=rows,summary=summary))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--report",action="store_true")
    a=p.parse_args()
    cv2.setNumThreads(1)
    root=Path(os.environ["SP"])
    folder=Path(os.environ["REPLAY"])/"real/meshes"
    if a.report:
        combine(root,Path(os.environ["VROOT"])/"evidence/perception")
    else:
        runs=[x for x in atlas.jobs(root) if x[1]!="hand"]
        for args in runs[a.rank::a.shards]:
            check(root,folder,*args)
