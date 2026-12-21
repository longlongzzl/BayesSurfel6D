"""Development results with exact and approximate repeat filtering reported separately."""
from collections import Counter
from pathlib import Path
import argparse,os,json,gzip
import numpy as np
import cv2
from benchmarks import array_reuse as reuse,array_localize_report as score
from benchmarks.matched_pose import digest


def score_lag(d,key,ground):
    ids,Y=ground
    values=[d[key+n] for n in ["frame","lag","sensor","delay","state","proposal"]]
    t,lag,j,delay,state,proposal=values
    present=(j>=0)&(lag>0)
    t,lag,j,delay,state,proposal=[a[present] for a in values]
    selected=delay[np.arange(len(t)),j,2:]
    filtered=(selected>0).any(1)
    exact=selected[:,0]>0
    hit=state=="joint"
    pairs=np.isin(t,ids)&np.isin(t-lag,ids)
    change=np.full((len(t),2),-1.)
    err=change.copy()
    now=Y[np.searchsorted(ids,t[pairs])]
    then=Y[np.searchsorted(ids,(t-lag)[pairs])]
    change[pairs]=score.error(then,now,np.eye(4))
    err[pairs]=score.error(proposal[pairs],now,Y[0])
    far=pairs&(change>=[10.,5.]).any(1)
    ok=hit&pairs&(err<[10.,5.]).all(1)
    row=dict(count=len(t),paired=int(sum(pairs)),far=int(sum(far)),held=int(sum(filtered)),
             exact=int(sum(exact)),held_far=int(sum(far&filtered)),output=int(sum(hit)),
             close_output=int(sum(hit&pairs&~far)),missing_output=int(sum(hit&~pairs)),
             output_far=int(sum(hit&far)),pass_far=int(sum(far&ok)),
             unfiltered_output_far=int(sum(far&hit&~filtered)),
             unfiltered_wrong_far=int(sum(far&hit&~filtered&~ok)),
             mismatch=int(sum(filtered&~(selected==lag[:,None]).any(1))))
    trace=dict(frame=t.tolist(),lag=lag.tolist(),camera=j.tolist(),held=filtered.tolist(),
               state=state.tolist(),motion=change.round(5).tolist(),error=err.round(5).tolist())
    return row,trace


def evaluate(root,asset,g):
    m,C,first,src,prior,proof=reuse.old.source.read(root,asset,g)
    d,control,record=reuse.read(root,asset,g)
    names=src["input"]["names"]
    labels=["bundle","outline","history"]
    history=[]
    traces=[]
    rows={}
    for j,name in enumerate(names):
        ids,Y=next(score.truth(root,"hand",name))
        if not j:
            primary=(ids,Y)
        f,k,iy=np.intersect1d(d["frame"],ids,return_indices=True)
        camera=[]
        for values in [prior,control,d]:
            q=np.linalg.inv(C[j])@values["proposal"][k]@C[j]
            e=score.error(q,Y[iy],Y[0])
            camera.append(np.c_[e,values["state"][k]=="joint"])
        stack=np.stack(camera,axis=1)
        traces.append(dict(camera=name,frames=f.tolist(),values=stack.round(5).tolist()))
        history.append(stack)
        rows[name]=score.reduce_scores(stack,labels)
    all_views=score.reduce_scores(np.concatenate(history),labels)
    before=d["delay"]
    for raw in [control,d]:
        used=raw["state"]=="joint"
        assert (np.sum(raw["votes"][used]>0,axis=1)>=2).all()
        assert (raw["votes"][used]>=0).all()
        assert np.all(raw["votes"][np.any(raw["delay"][:,:,2:]!=0,axis=2)]==0)
    dropped=d["frame"][d["state"]!="joint"].tolist()
    cases=score.outage_metrics(primary,control,"case_")
    risks={}
    details={}
    for mode,raw,key in [("duplicate32",control,"case_"),("duplicate",control,"extra_"),
                         ("jpeg_only",control,"repack_"),("jpeg_history",d,"known_"),("changed",d,"test_")]:
        risks[mode],details[mode]=score_lag(raw,key,primary)
    for tag in ["outage","one_only","missing_depth","one_40mm","opposed_25mm"]:
        assert cases[tag]["accepted"]==0
    same=bool(np.array_equal(control["state"],d["state"]) and
              np.allclose(control["proposal"],d["proposal"],rtol=0.,atol=1.e-11))
    adjusted=d["stage"]=="aligned"
    row=dict(n=len(d["frame"]),hash=record["hash"],control=record["source"]["parent"],
             base=proof["hash"],code=digest(__file__),cameras=rows,total=all_views,primary=rows[names[0]],
             discarded=dropped,equivalent=same,stages=dict(Counter(d["stage"].tolist())),
             adjustment_mm_deg=np.percentile(d["adjustment"][adjusted],[50,95,100],axis=0).tolist(),
             repeats=np.sum(before>0,axis=(0,1)).tolist(),risks=risks,cases=cases)
    print(g,[rows[names[0]][k]["ok10_5"] for k in labels],[all_views[k]["ok10_5"] for k in labels],
          [all_views[k]["ok5_3"] for k in labels],same,row["repeats"],flush=True)
    for mode,s in risks.items():
        print(g,mode,*[s[k] for k in ["count","held","far","held_far","output_far","pass_far",
              "unfiltered_output_far","unfiltered_wrong_far","mismatch"]],flush=True)
    path=root/"outlines54"/(g+"-scores.json")
    path.write_text(json.dumps(dict(result=row,lag=details,frames=traces),allow_nan=False,separators=(",",":")))


def report(root,dest):
    groups={}
    traces={}
    for g in reuse.old.source.fit.repair.trial.GROUPS:
        path=root/"outlines54"/(g+"-scores.json")
        raw=json.loads(path.read_text())
        row=raw.pop("result")
        assert row["code"]==digest(__file__)
        assert row["hash"]==digest(root/"outlines54"/(g+"-reuse.npz"))
        assert row["control"]==digest(root/"outlines54"/(g+".npz"))
        groups[g]=row
        traces[g]=raw
    path=dest/"array_outline.json.gz"
    path.write_bytes(gzip.compress(json.dumps(traces,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    note=dict(groups=groups,trace=digest(path),order=["bundle","outline","history"],
        repeats=["identical color","identical depth","identical pair","near repetition"],
        description="Three development recordings. Each group shares the same hand motion. "
          "The template and calibrated sensor transforms are fixed before the query suffix. "
          "Success requires less than 10 mm and 5 degrees with an output. Additional stringent scores "
          "use 5 mm and 3 degrees. The withheld-frame checks substitute one stale exposure at a time. "
          "Pose initialization in a challenge is cold, the preceding sensor history is available. "
          "The state can be joint if at least two other sensors still agree after removal. "
          "Previously seen JPEG and noise perturbations are separated from new challenge times with "
          "different lags, crop, codec quality and depth gaps. They are not new object recordings. "
          "Far requires a labeled motion of 10 mm or 5 degrees. No guarantee on unseen camera delay.")
    (dest/"array_outline.json").write_text(json.dumps(note,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--group",choices=reuse.old.source.fit.repair.trial.GROUPS)
    args=p.parse_args()
    cv2.setNumThreads(1)
    root=Path(os.environ["SP"])
    if args.group:
        evaluate(root,Path(os.environ["REPLAY"])/"real/array",args.group)
    else:
        report(root,Path(os.environ["VROOT"])/"evidence/perception")
