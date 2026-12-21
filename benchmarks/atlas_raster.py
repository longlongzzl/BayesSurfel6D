"""Bilinear chart renderer with a depth buffer, pale grey denotes missing colour."""
from numba import njit
import numpy as np
import cv2


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-15)


def normals(p,f):
    t=p[f]
    vec=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    n=np.column_stack([np.bincount(f.ravel(),np.repeat(row,3),minlength=len(p)) for row in vec.T])
    return unit(n)


@njit(cache=True)
def draw(verts,light,f,uv,image,w,h,bg,distinguish):
    canvas=np.empty((h,w,3),np.uint8)
    canvas[:]=bg
    depth=np.full((h,w),np.inf,np.float32)
    for i in range(len(f)):
        a,b,c=f[i]
        x,y,z=verts[a]
        u,v,d=verts[b]
        r,s,e=verts[c]
        x0=max(0,int(np.ceil(min(x,u,r))))
        y0=max(0,int(np.ceil(min(y,v,s))))
        x1=min(w-1,int(np.floor(max(x,u,r))))
        y1=min(h-1,int(np.floor(max(y,v,s))))
        u-=x
        v-=y
        r-=x
        s-=y
        det=u*s-v*r
        if abs(det)<1.e-8:
            continue
        for iy in range(y0,y1+1):
            for ix in range(x0,x1+1):
                q=((ix-x)*s-(iy-y)*r)/det
                t=((iy-y)*u-(ix-x)*v)/det
                p=1.-q-t
                if min(p,q,t)<-1.e-6:
                    continue
                dep=z*p+d*q+e*t
                if dep<depth[iy,ix]:
                    depth[iy,ix]=dep
                    gx=uv[i,0,0]*p+uv[i,1,0]*q+uv[i,2,0]*t
                    gy=uv[i,0,1]*p+uv[i,1,1]*q+uv[i,2,1]*t
                    cx=int(gx)
                    cy=int(gy)
                    dx=gx-cx
                    dy=gy-cy
                    L=light[a]*p+light[b]*q+light[c]*t
                    for k in range(3):
                        value=L*((image[cy,cx,k]*(1.-dx)+image[cy,cx+1,k]*dx)*(1.-dy)
                           +(image[cy+1,cx,k]*(1.-dx)+image[cy+1,cx+1,k]*dx)*dy)
                        if distinguish and det>0:
                            value=value*.22+68.+k*10.
                        canvas[iy,ix,k]=min(value,255.)
    return canvas


def matrix(yaw,elev):
    a,b=np.radians([yaw,elev])
    u,v=np.cos(a),np.sin(a)
    s,t=np.cos(b),np.sin(b)
    return np.array([[u,0,v],[v*t,s,-u*t],[-s*v,t,s*u]])


def raster(mesh,center,span,yaw=0,elev=0,w=400,h=400,aa=2,kind="rgb",back=True):
    P=matrix(yaw,elev)
    xyz=(mesh["p"]-center)@P.T
    xyz[:,:2]=xyz[:,:2]*(min(w,h)*aa*.86/span)+[w*aa*.5,h*aa*.5]
    f=mesh["faces"]
    base=mesh.get("normal")
    if base is None:
        base=normals(mesh["p"],f)
    n=base@P.T
    light=.82+.23*np.maximum(0.,n@np.array([-.36,-.46,-.81]))
    if kind=="raw":
        light[:]=1.
    pic=mesh["picture"]
    uv=mesh["uv"]
    if (not np.isfinite(uv).all() or uv.shape!=(len(f),3,2)
         or np.any(uv<0.) or np.any(uv+1.01>=[pic.shape[1],pic.shape[0]])):
        raise ValueError("atlas coordinates outside image")
    data=draw(xyz,light,f,uv,pic,w*aa,h*aa,np.array([235,241,245],np.uint8),back)
    return cv2.resize(data,(w,h),interpolation=cv2.INTER_AREA)
