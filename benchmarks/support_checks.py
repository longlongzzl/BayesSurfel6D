"""Synthetic depth from exact ray-box intersections on an oblique table."""
import numpy as np
from scipy.spatial.transform import Rotation
from metric_init.support import localize, track_center


def observation(yaw=0., pitch=.58, lift=0., noise=.001, crop=False, hand=False, seed=1234):
    h,w=340,440
    K=np.array([[453.,0.,221.],[0.,453.,171.],[0.,0.,1.]])
    z=np.array([0.,-np.cos(pitch),-np.sin(pitch)])
    x=np.array([1.,0.,0.])
    frame=np.column_stack([x,np.cross(z,x),z])
    R=frame@Rotation.from_rotvec([0.,0.,yaw]).as_matrix()
    mid=np.array([0.,0.,.75])+z*lift
    off=z@np.array([0.,0.,.75])-.05
    dh,dw=np.indices((h,w))
    rays=np.stack([dw,dh,np.ones_like(dw)],-1)@np.linalg.inv(K).T
    table=np.where(rays@z<-.12,off/np.minimum(-.12,rays@z),0.)
    spans=np.array([.060,.033,.050])
    a=rays@R
    t0,t1=[(mid@R+c*spans)/np.where(abs(a)<1.e-9,1.e-9,a) for c in (1.,-1.)]
    lo,hi=np.minimum(t0,t1).max(-1),np.maximum(t0,t1).min(-1)
    mask=(hi>=lo)&(lo>0)&(lo<table)
    d=np.where(mask,lo,table)
    if hand:
        front=(dw>238)&(dw<278)&(dh>122)&(dh<237)
        d[front]=.48
        mask[front]=False
    rng=np.random.default_rng(seed)
    d=d+rng.normal(0.,noise,d.shape)
    if crop:
        K[0,2]-=211.
        d,mask=d[:,211:],mask[:,211:]
    return d,K,mask,mid,R


def main():
    residual,rotation,axes=[],[],[]
    for pitch in (.37,.58,.91):
        for j in range(12):
            d,K,m,center,R=observation(yaw=j*.13,pitch=pitch,seed=1234+j)
            p,=localize(d,K,m[None])
            assert p is not None
            residual.append(1000*np.linalg.norm(p.center-center))
            rotation.append(np.rad2deg(np.arccos(np.clip(R[:,2]@p.pose[:3,2],-1.,1.))))
            if p.axis!="view":
                axes.append(np.rad2deg(np.arccos(np.clip(abs(R[:,0]@p.pose[:3,0]),0.,1.))))
            assert np.isclose(np.linalg.det(p.pose[:3,:3]),1.)
    print("36 tilted noisy objects. Centre mm, support degrees, conditional axis degrees:",
          [np.quantile(x,[.5,.95,1]).round(2).tolist() for x in (residual,rotation,axes)])
    assert max(residual)<9 and max(rotation)<.3 and len(axes)>=30 and max(axes)<2.
    print("axes",len(axes))
    for opt in (dict(lift=.024),dict(lift=.060),dict(crop=True),dict(hand=True)):
        d,K,m,*_=observation(**opt)
        p,=localize(d,K,m[None])
        print(opt,p.flags if p else "none")
        assert p is None or not p.reliable_support
    d,K,m,center,R=observation()
    p,=localize(d,K,m[None].astype(np.uint8)*255)
    assert p.reliable_support
    import cv2
    for size in (3,5,7):
        for op in (cv2.erode, cv2.dilate):
            m2=op(m.astype(np.uint8),np.ones((size,size),np.uint8))
            q,=localize(d,K,m2[None])
            assert q is not None and np.linalg.norm(q.center-center)<.02
    assert not any(localize(np.where(m,d,0),K,m[None]))
    assert not any(localize(np.zeros_like(d),K,m[None]))
    assert not any(localize(d,K,(m*0)[None]))
    sequence=np.tile(np.eye(4),(2,1,1))
    sequence[1,:3,3]=[.02,.04,.07]
    assert np.allclose(np.diff(track_center(p,sequence),axis=0),sequence[1,:3,3])
    for bad in [np.zeros((3,3)),K*np.nan,K[:2]]:
        try:
            localize(d,bad,m[None])
        except ValueError:
            continue
        raise AssertionError("accepted bad camera")


if __name__=="__main__":
    main()
