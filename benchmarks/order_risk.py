"""Causal disagreement scores and offline, tie-aware selective risk."""
from __future__ import annotations

import numpy as np


LEVELS = (20,40,60,80,100)


def anchors(depth,K,box,prompts):
    """Median observed camera point within each initialization prompt, in metres."""
    if (box is not None)==bool(prompts):
        raise ValueError("expected masks or one box")
    depth = np.asarray(depth,dtype=np.float64)
    if depth.ndim!=2 or np.asarray(K).shape!=(3,3):
        raise ValueError("malformed depth or camera")
    if box is not None:
        y,x = np.indices(depth.shape)
        x0,y0,x1,y1 = box
        prompts = {0:(x>=x0)&(x<=x1)&(y>=y0)&(y<=y1)}
    if sorted(prompts)!=list(range(len(prompts))):
        raise ValueError("unpaired masks")
    origin = []
    for index in range(len(prompts)):
        m = np.asarray(prompts[index])
        if m.shape!=depth.shape:
            raise ValueError("unexpected mask shape")
        v,u = np.where((m>0)&np.isfinite(depth)&(depth>0.))
        if not len(v):
            raise ValueError("no measured anchor")
        rays = np.column_stack([u,v,np.ones(len(u))])@np.linalg.inv(K).T
        origin.append(np.median(rays*depth[v,u,None],axis=0))
    return np.array(origin)


def disagreement(p,q,origin):
    """Relative trajectories map the first camera coordinates into the current camera."""
    p,q = np.asarray(p,dtype=np.float64),np.asarray(q,dtype=np.float64)
    if (p.ndim!=4 or p.shape[2:]!=(4,4) or p.shape!=q.shape or
            np.asarray(origin).shape!=(p.shape[1],3)):
        raise ValueError("unpaired trajectory")
    delta = p[:,:,:3]-q[:,:,:3]
    disp = np.linalg.norm((delta[:,:,:,:3]@origin[None,:,:,None])[...,0]+delta[:,:,:,3],axis=-1)
    chord = np.linalg.norm(delta[:,:,:,:3],axis=(-2,-1))/np.sqrt(8.)
    angle = np.degrees(2*np.arcsin(np.clip(chord,0.,1.)))
    risk = np.maximum(disp/.010,angle/5.)
    if not np.isfinite(risk).all():
        raise ValueError("nonfinite risk")
    return risk


def rank_scores(poses,first,second,native0,native1,state,origin):
    """No reference labels or future frames are required to compute these four scores."""
    old = np.concatenate([poses[:1],poses[:-1]],axis=0)
    primary = np.maximum(disagreement(poses,first,origin),disagreement(poses,second,origin))
    if state.shape!=primary.shape or not np.isin(state,[0,1,2]).all():
        raise ValueError("invalid state codes")
    return dict(order=primary,native=disagreement(native0,native1,origin),
                speed=disagreement(poses,old,origin),state=state)


def retain(values,percent):
    """Keep a fraction of every observation tied at the quantile."""
    v = np.asarray(values,float)
    if v.ndim!=1 or not len(v) or not np.isfinite(v).all() or not 0<percent<=100:
        raise ValueError("invalid selection")
    target = len(v)*percent/100.
    where = int(np.ceil(target))-1
    threshold = np.partition(v,where)[where]
    before,equal = v<threshold,v==threshold
    weights = before.astype(float)
    weights[equal] = (target-before.sum())/equal.sum()
    if not np.isclose(weights.sum(),target) or np.any(weights<0.) or np.any(weights>1.):
        raise ArithmeticError("inexact coverage")
    return weights


def risks(scores,correct):
    errors = 100.*(~np.asarray(correct,dtype=bool))
    summary = {}
    for method,z in scores.items():
        if z.shape!=errors.shape:
            raise ValueError("unaligned correctness labels")
        for p in LEVELS:
            w = retain(z,p)
            summary[f"{method}_{p}"] = float(np.average(errors,weights=w))
    keep = scores["order"]<=1.
    if not np.any(keep):
        raise ValueError("the aligned first frame must have zero disagreement")
    summary["gate_coverage"] = 100.*float(np.mean(keep))
    summary["gate_error"] = float(errors[keep].mean())
    summary["error"] = float(errors.mean())
    return summary
