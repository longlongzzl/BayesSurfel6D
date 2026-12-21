"""Same-frame scoring of fixed geometry, motion, dropouts and time-shifted views. No fit."""
import gzip,json,os
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from benchmarks import array_localize as trial,array_outages as stress,array_veto as veto
from benchmarks.readout_report import truth
from benchmarks.matched_pose import digest


def error(P,Y,Y0):
    p=P@Y0
    difference=(p-Y)[:,:3,3]
    rotation=Rotation.from_matrix(p[:,:3,:3]@Y[:,:3,:3].transpose(0,2,1))
    return np.c_[1.e3*np.linalg.norm(difference,axis=1),rotation.magnitude()*180./np.pi]


def mask(e,limit=(10,5)):
    return (e[:,:2]<limit).all(1)&(e[:,2]>0.)


def summary(e,source):
    valid=e[:,2]>0
    ok=mask(e)
    prior=mask(source)
    d=e[valid,:2]
    out=dict(n=len(e),accepted=len(d),ok10_5=int(ok.sum()),ok5_3=int(mask(e,[5,3]).sum()),
        ok20_10=int(mask(e,[20,10]).sum()),gained=int(sum(ok&~prior)),lost=int(sum(~ok&prior)),
        flips=int(sum(d[:,1]>=90.)),above15=int(sum(d[:,1]>=15.)))
    if len(d):
        out.update(median=np.median(d,0).tolist(),p95=np.percentile(d,95,axis=0).tolist(),
                   worst=np.max(d,0).tolist())
    return out


def reduce_scores(e,labels):
    return {k:summary(e[:,j],e[:,0]) for j,k in enumerate(labels)}


def per_camera(ground,methods,C,slot):
    ids,y=ground
    a=methods["joint"]
    f,pos,iy=np.intersect1d(a["frame"],ids,return_indices=True)
    result={}
    for key,v in methods.items():
        if key=="reference_only" and slot!=0:
            continue
        assert np.array_equal(v["frame"],a["frame"])
        X=np.linalg.inv(C)@v["proposal"][pos]@C
        accept=v["state"][pos]=="joint"
        if key in ("initial_pair","reference_only"):
            accept=v["state"][pos]!="missing"
        e=error(X,y[iy],y[0])
        result[key]=np.c_[e,accept]
    original=error(a["live"][pos,slot],y[iy],y[0])
    result=dict(live=np.c_[original,np.ones(len(f))],**result)
    return f,result


def outage_metrics(ground,cases,prefix=""):
    ids,y=ground
    labels={t:i for i,t in enumerate(ids)}
    lookup=lambda k:cases[prefix+k]
    f=lookup("frame")
    states=lookup("state")
    groups=lookup("variant")
    result={}
    for tag in np.unique(groups):
        choose=groups==tag
        usable=choose&np.isin(f,ids)
        ii=np.array([labels[t] for t in f[usable]],int)
        active=states[usable]=="joint"
        e=error(lookup("proposal")[usable],y[ii],y[0])
        record=dict(n=int(choose.sum()),accepted=int(sum(states[choose]=="joint")),
                    states=dict(Counter(states[choose].tolist())),labelled=len(ii),
                    ok=int(sum(active&(e<[10,5]).all(1))),
                    rejected_would_pass=int(sum((~active)&(states[usable]!="missing")&(e<[10,5]).all(1))))
        if tag=="one_lag" or tag=="shifted":
            delay=lookup("lag") if prefix else np.full(len(f),32)
            ok=usable&np.isin(f-delay,ids)
            now=np.stack([y[labels[t]] for t in f[ok]])
            older=np.stack([y[labels[t]] for t in (f-delay)[ok]])
            diff=error(older,now,np.eye(4))
            far=(diff>=[10.,5.]).any(1)
            old=lookup("prior")[ok] if prefix else states[ok]
            accepted=states[ok]=="joint"
            record.update(paired=len(diff),far=int(far.sum()),far_accepted=int(sum(accepted&far)),
                far_before=int(sum((old=="joint")&far)),
                accurate_on_far=int(sum(accepted&far&(error(lookup("proposal")[ok],now,y[0])<[10,5]).all(1))),
                ambiguous_accepted=int(sum(accepted&~far)),missing_pairs=int(sum(choose&~ok)),
                far_frames=f[ok][far&accepted].tolist())
        result[tag]=record
    return result


def results(root,asset,g):
    mesh,C,first,src,info=trial.prepare(root,asset,g)
    methods={}
    signatures={}
    for k in trial.VARIANTS:
        d,doc=trial.verify(root,g,k,info)
        methods[k]=d
        signatures[k]=doc["hash"]
    cases,case_proof=stress.verify(root,g,info)
    checked,proof=veto.verify(root,g,info)
    assert proof["outages"]==case_proof["hash"] and proof["base"]==signatures["joint"]
    methods["checked"]=checked
    signatures.update(checked=proof["hash"],outages=proof["outages"])
    labels=["live","initial_pair","uncorrected","no_history","joint","checked"]
    all_views=[]
    detail=[]
    camera={}
    for j,name in enumerate(info["names"]):
        target=next(truth(root,"hand",name))
        frames,by_key=per_camera(target,methods,C[j],j)
        camera[name]={k:summary(v,by_key["live"]) for k,v in by_key.items()}
        stack=np.stack([by_key[k] for k in labels],axis=1)
        all_views.append(stack)
        detail.append(dict(camera=name,frames=frames.tolist(),values=stack.round(5).tolist()))
        if not j:
            primary=target
    a=methods["joint"]
    scores=reduce_scores(np.concatenate(all_views),labels)
    record=dict(signatures=signatures,inputs=info,n=len(a["frame"]),observations=a["readable"].size,
        unreadable=int(sum(~a["readable"].ravel())),reference=info["names"][0],cameras=camera,
        all_views=scores,applied=dict(Counter(checked["state"].tolist())),invalid_input=case_proof["guard_checks"],
        rejected=checked["frame"][checked["state"]!="joint"].tolist(),
        stress=outage_metrics(primary,cases),rescored=outage_metrics(primary,checked,"case_"),
        novel_lags=outage_metrics(primary,checked,"extra_"),
        times={k:np.percentile(d["ms"][2:],[50,95]).tolist() for k,d in methods.items() if "ms" in d})
    print(g,record["applied"],"all",scores["checked"]["n"],
          [scores[k]["ok10_5"] for k in labels],"lead",
          [camera[record["reference"]][k]["ok10_5"] for k in labels],flush=True)
    print(g,record["novel_lags"]["shifted"],flush=True)
    return record,detail,labels


def main():
    root=Path(os.environ["SP"])
    asset=Path(os.environ["REPLAY"])/"real/array"
    dest=Path(os.environ["VROOT"])/"evidence/perception"
    table={}
    errors={}
    for g in trial.trial.GROUPS:
        table[g],errors[g],order=results(root,asset,g)
    path=dest/"array_localization.json"
    data=path.with_suffix(".json.gz")
    data.write_bytes(gzip.compress(json.dumps(errors,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    doc=dict(groups=table,detail=digest(data),columns=["mm","deg","used"],order=order,source=digest(__file__),
        definition="Each motion is one trial. Correlated views are listed separately and as a micro total. "
        "Strict simultaneous thresholds on all labelled frames, an abstention is a miss. Quantiles on "
        "emitted estimates only. Labels enter scores as Q(t) @ Y(0) in each sensor frame. "
        "Causal suffix from 1080 after fixed prefix calibration, model generation and validation. "
        "Live is the archived causal single-sensor pose per camera with the common initial mask seed. "
        "Initial pair uses zero and preceding synchronized RGB-D views, both with multi-view proposals. "
        "Uncorrected uses V47 geometry, identical for unchanged shapes. No history omits temporal seeds. "
        "Reference-only uses the same multi-view model but one current image and no history, evaluated "
        "as a diagnostic estimate only. Joint requires depth agreement, checked adds unilateral reprojection "
        "veto. No physical control. Timings in ms exclude prior steps and I/O, measured with concurrent jobs.",
        challenges="18 equally spaced challenges per motion. Authentic target time visible in ordinary data. "
        "Stale inputs have a forged timestamp, otherwise synchronization rejects before solving. Far if the "
        "two labelled object poses differ by at least 10 mm or 5 degrees. Extra lags of 7, 17, 47 frames "
        "at other targets were added after inspecting the 32-frame cases. Diagnostic development data, "
        "not a new collection. Reentry clears only the array history, not the upstream V24 mask and proposal "
        "stream. One-only and one-out are different controls. Noisy depth is 1.5 mm std with 1.5% blanks. "
        "rejected_would_pass uses a diagnostic pose and excludes missing proposals.")
    path.write_text(json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    main()
