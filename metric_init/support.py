"""Calibrated surface measurements for frame-zero localization. No CAD, labels or dimensions."""
from dataclasses import dataclass

import cv2
import numpy as np



def unit(a):
    return a/max(1.e-9,np.linalg.norm(a))


def unproject(depth,K):
    K=np.asarray(K,dtype=float)
    if (K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<1.
          or abs(np.linalg.det(K))<1.e-8 or not np.allclose(K[2],[0.,0.,1.]) or np.ndim(depth)!=2):
        raise ValueError("invalid depth calibration")
    depth=np.where(np.isfinite(depth)&(depth>.05)&(depth<4.),depth,0.)
    v,u=np.indices(depth.shape)
    return np.stack([u,v,np.ones_like(u)],axis=-1)@np.linalg.inv(K).T*depth[:,:,None]


def plane_ring(xyz,foreground):
    foreground=foreground.astype(np.uint8)
    valid=(xyz[:,:,2]>.05)&(xyz[:,:,2]<4.)&np.isfinite(xyz).all(-1)
    if (valid&foreground.astype(bool)).sum()<100:
        return
    ring=cv2.distanceTransform(1-foreground,cv2.DIST_L2,5)
    band=(ring>7)&(ring<116)
    height=np.median(xyz[valid&(foreground>0),2])
    p=xyz[valid&band&(np.abs(xyz[:,:,2]-height)<.46)]
    if len(p)<400:
        return
    rng=np.random.default_rng(80531)
    a,b,c=p[rng.integers(0,len(p),(3,96))]
    n=np.cross(b-a,c-a)
    n/=np.maximum(1.e-9,np.linalg.norm(n,axis=1,keepdims=True))
    t=(a*n).sum(1)
    trial=p[::max(1,len(p)//1800)]
    votes=(np.abs(trial@n.T-t)<.005).sum(0)
    votes[(np.linalg.norm(n,axis=1)<.99)|(np.abs(t)<.035)]=0
    k=np.argmax(votes)
    if votes[k]<.35*len(trial):
        return
    normal=n[k]
    offset=t[k]
    for tau in (.009,.006,.004):
        use=p[np.abs(p@normal-offset)<tau]
        if len(use)<220:
            return
        ctr=use.mean(0)
        _,s,V=np.linalg.svd(use-ctr,full_matrices=False)
        if s[1]<.25:
            return
        normal=V[-1]
        offset=float(normal@ctr)
        if offset>0.:
            normal,offset=-normal,-offset
    return normal,offset,len(use)/len(p)


def visible(xyz,mask,plane):
    N,b,_=plane
    inner=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))>0
    points=xyz[inner]
    h=points@N-b
    valid=(h>.003)&(h<.5)&np.isfinite(points).all(1)&(points[:,2]>.05)
    if valid.sum()<100:
        return
    points=points[valid]
    median=np.median(points[:,2])
    return points[np.abs(points[:,2]-median)<.155]


def basis(plane,pts):
    N,b,_=plane
    u=np.cross(N,unit(pts.mean(0)))
    if np.linalg.norm(u)<.05:
        e=np.eye(3)[np.argmin(abs(N))]
        u=e-N*(e@N)
    u=unit(u)
    v=np.cross(N,u)
    return np.column_stack([u,v,N]),N*b


@dataclass
class Measurement:
    pose: np.ndarray                   # T_camera_object, not T_camera_CAD
    observed_span: np.ndarray          # visible extents along this frame, bottom from support
    raw_median: np.ndarray
    plane: np.ndarray
    plane_inliers: float
    support_gap: float
    cap_used: bool
    flags: tuple
    points: int
    axis: str

    @property
    def center(self):
        return self.pose[:3,3]

    @property
    def reliable_support(self):
        return not set(self.flags).intersection(
            {"above_support","occluder","boundary","floating","one_face","weak_table","depth_gap"})

    def project(self, K, points):
        q=(np.asarray(points)@self.pose[:3,:3].T+self.center)@K.T
        if np.any(q[...,2]<=0.):
            raise ValueError("point behind camera")
        return q[...,:2]/q[...,2:]


def _boundary(mask,z,median):
    flags=[]
    if (mask[:2].any() or mask[-2:].any() or mask[:,:2].any() or mask[:,-2:].any()):
        flags.append("boundary")
    surround=cv2.dilate(mask.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)&~mask
    d=z[surround]
    if len(d)>0 and np.mean((d>.05)&(d<median-.02))>.08:
        flags.append("occluder")
    if np.mean(z[mask]<=.05)>.35:
        flags.append("depth_gap")
    return flags


def _through(xyz,K,pts,normal,bottom):
    """Back-project possible contact points from the low visible rim.

    If the rays see empty space between a raised object and its support,
    the tabletop assumption is contradicted. Missing rays provide no support.
    """
    h=pts@normal-bottom
    take=h<=np.quantile(h,.08)
    p=pts[take]-(h[take,None]-.008)*normal
    q=p@K.T
    x,y=np.rint(q[:,:2]/np.maximum(q[:,2:],.03)).astype(int).T
    a,b=xyz.shape[:2]
    ok=(x>=0)&(x<b)&(y>=0)&(y<a)
    if ok.sum()<20:
        return False
    gap=xyz[y[ok],x[ok],2]-p[ok,2]
    return np.mean(gap>.010)>.6


def _object_axes(local):
    """An observable horizontal long axis modulo pi. Otherwise retain the viewing frame."""
    xy=local[::max(1,len(local)//1500),:2]
    theta=np.linspace(0,np.pi/2,64,endpoint=False)
    u=np.array([np.cos(theta),np.sin(theta)])
    v=np.array([-u[1],u[0]])
    widths=[]
    for axes in (u,v):
        low,high=np.quantile(xy@axes,[.015,.985],axis=0)
        widths.append(high-low)
    a,b=widths
    k=int(np.argmin(a*b))
    ratio=min(a[k],b[k])/max(a[k],b[k],1.e-7)
    # Narrow visible strips and almost-square outlines do not determine yaw.
    if ratio>.78 or ratio<.16 or min(a[k],b[k])<.013:
        return np.eye(3),"view"
    d=u[:,k] if a[k]>b[k] else v[:,k]
    if d[np.argmax(abs(d))]<0:
        d=-d
    return np.array([[d[0],-d[1],0.],[d[1],d[0],0.],[0.,0.,1.]]),"span_mod_pi"


def _measure(xyz,K,mask,plane):
    pts=visible(xyz,mask,plane)
    if pts is None or len(pts)<100:
        return
    R,b=basis(plane,pts)
    local=(pts-b)@R
    lo,hi=np.quantile(local,[.008,.992],axis=0)
    height=float(np.quantile(local[:,2],.993))
    center=(lo+hi)*.5
    center[2]=height*.5
    flags=_boundary(mask,xyz[:,:,2],np.median(pts[:,2]))
    if lo[2]>.018:
        flags.append("above_support")
        if _through(xyz,K,pts,*plane[:2]):
            flags.append("floating")
    if plane[2]<.5:
        flags.append("weak_table")
    if (hi[1]-lo[1]<.012 or height-lo[2]<.012):
        flags.append("one_face")
    if height>.46 or hi[0]-lo[0]<.007 or height<.008:
        return
    # Depth at a narrow, horizontally central crown can be a better radial
    # witness than the nearly planar front. Never turn that cue into a CAD identity.
    upper=local[local[:,2]>=height-max(.006,.045*height)]
    width=hi[0]-lo[0]
    cap=(len(upper)>18 and np.ptp(upper[:,0])<.54*width and
         abs(np.median(upper[:,0])-center[0])<.15*width and not flags)
    if cap:
        center[1]=np.clip(np.median(upper[:,1]),center[1]-.17*width,center[1]+.17*width)
    axes,kind=_object_axes(local-center)
    if kind=="span_mod_pi" and not cap:
        full=local@axes
        top=full[full[:,2]>height-.005,:2]
        l,r=np.quantile(full,[.008,.992],axis=0)
        # Only let a wide, flat upper face move the horizontal centre into the box frame.
        if len(top)>max(.06*len(full),30):
            cover=np.ptp(np.quantile(top,[.02,.98],axis=0),axis=0)
            if min(cover/np.maximum(r[:2]-l[:2],.001))>.57:
                center[:2]=(((l+r)*.5)@axes.T)[:2]
    measured=(local-center)@axes
    span=np.ptp(np.quantile(measured,[.008,.992],axis=0),axis=0)
    span[2]=height
    if hi[1]-lo[1]<.38*width:
        flags.append("partial_depth")
    if kind=="view":
        flags.append("yaw_unspecified")
    if "floating" in flags or "above_support" in flags:
        # Do not silently put a raised object onto the table. Return a visible-only proxy.
        center[2]=.5*(lo[2]+height)
        span[2]=height-lo[2]
    pose=np.eye(4)
    pose[:3,:3],pose[:3,3]=R@axes,R@center+b
    return Measurement(pose,span,np.median(pts,axis=0),np.r_[plane[0],plane[1]],float(plane[2]),
                       float(lo[2]),bool(cap),tuple(flags),len(pts),kind)


def localize(depth,K,masks):
    """Depth is metric optical z, masks are N×H×W. Missing support returns None per instance."""
    depth=np.asarray(depth)
    masks=np.asarray(masks)
    K=np.asarray(K,dtype=float)
    if (masks.ndim!=3 or masks.shape[1:]!=depth.shape or len(masks)==0 or
            not np.isfinite(masks).all() or np.any(masks<0)):
        raise ValueError("object masks require a shared calibrated image plane")
    masks=masks>0
    xyz=unproject(depth,K)
    plane=plane_ring(xyz,masks.any(0))
    if plane is None:
        return [None]*len(masks)
    return [_measure(xyz,K,m,plane) for m in masks]


def track_center(initial,relative):
    """Compose without scene labels or initial-pose alignment. Return camera-frame positions."""
    T=np.asarray(relative,dtype=float)
    if T.ndim!=3 or T.shape[1:]!=(4,4) or not np.isfinite(T).all():
        raise ValueError("expected a sequence of finite transforms")
    if not len(T) or not np.allclose(T[0],np.eye(4),atol=2.e-5):
        raise ValueError("relative transforms must originate at frame zero")
    return T[:,:3,:3]@initial.center+T[:,:3,3]
