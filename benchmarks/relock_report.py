"""Detached equality, pose errors and regressions for all 19 objects and both mask paths."""
import argparse
from pathlib import Path
import json
import numpy as np

from benchmarks.transfer_report import paired,harm,METRICS
from benchmarks.matched_pose import digest
from benchmarks.matched_masks import write_once
from benchmarks.matched_score import stats
from benchmarks.alignment_trials import verified
from benchmarks.tile_trials import suite


def simplified(vector):
    keys=("ADD_mm","ADDS_mm","mm","deg","turn")
    return {k:None if not np.isfinite(x) else float(x*1000. if j<3 else x)
            for j,(k,x) in enumerate(zip(keys,vector))}


def events(ev,ids,errors):
    intervals=[]
    for i in np.flatnonzero(ev[:,5]):
        end=next((t for t in range(i+1,len(ev)) if ev[t,5] or not ev[t,6]),len(ev))
        select=(ids>=i)&(ids<end)
        after=np.flatnonzero(ids==end)
        order=list(map(int,ev[i,10:12]))
        if max(order)>=i or len(set(order))<2:
            raise ValueError("invalid reference frame pair")
        intervals.append(dict(first=int(i),last=int(end-1),keys=order,scored=int(select.sum()),
             median=[simplified(np.median(x[select],0)) if select.any() else None for x in errors],
             release=[simplified(x[after[0]]) if len(after) else None for x in errors]))
    return intervals


def evaluate(base,pred,score,reference,method):
    rows={}
    for mode in ("causal","provided"):
        out=[]
        for name in suite.YMT_SEQS:
            key=name+"__"+mode
            meta=json.loads((base/"ym_inputs"/(name+".json")).read_text())
            a,b,c=[verified(base/folder,key,meta[mode]) for folder in ("ym_v20",pred,reference)]
            assert np.array_equal(a["events"],b["events"][:,:,:21])
            assert np.allclose(b["poses"],c["poses"],rtol=0.,atol=1.e-6)
            assert np.array_equal(b["events"][:,:,21:28],c["events"][:,:,21:28])
            for j,obj in enumerate(meta["objects"]):
                ev=b["events"][:,j,21:]
                with np.load(base/f"ym_score20/{key}__v20__{j}.npz") as old,np.load(
                     base/f"{score}/{key}__{method}__{j}.npz") as new:
                    ids=old["ids"]
                    assert np.array_equal(ids,new["ids"])
                    use=ev[ids,6]>0
                    assert np.array_equal(a["poses"][ids[~use],j],b["poses"][ids[~use],j])
                    ae,be=old["err"],new["err"]
                    item=dict(name=name,obj=obj,n=len(ids),checked=int(ev[:,0].sum()),
                        affected=int(use.sum()),**harm(ae,be),rates=[stats(ids,q) for q in (ae,be)],
                        intervals=events(ev,ids,(ae,be)))
                    out.append(item)
        assert len(out)==19 and sum(x["n"] for x in out)==24848
        rows[mode]=dict(rows=out)
        for metric in METRICS:
            values=np.array([[s[metric] for s in r["rates"]] for r in out])
            seqs=np.array([values[[row["name"]==name for row in out]].mean(0) for name in suite.YMT_SEQS])
            rows[mode][metric]=dict(sequence=seqs.mean(0).tolist(),instance=values.mean(0).tolist(),
                                       paired=paired(seqs[:,1]-seqs[:,0]))
            print(mode,metric,seqs.mean(0).round(3),values.mean(0).round(3))
        counts=dict(probes=sum(r["checked"] for r in out),active=sum(r["affected"] for r in out),
                    interventions=sum(len(r["intervals"]) for r in out))
        for k,item in (("mm20","gained"),("mm20","lost"),("deg10","gained"),("deg10","lost"),
                       ("adds20","lost"),("prev","jumps"),("next","jumps")):
            counts[k+"_"+item]=sum(r[k][item] for r in out)
        rows[mode]["totals"]=counts
        print(mode,counts)
    return dict(results=rows,pred=digest(base/score/(method+".json")),reference=digest(base/reference/"run.json"),
                scorer=digest(__file__))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--prediction",default="ym_v21")
    p.add_argument("--scores",default="ym_score21")
    p.add_argument("--reference",default="ym_return02")
    p.add_argument("--method",default="v21")
    a=p.parse_args()
    changes=evaluate(a.base,a.prediction,a.scores,a.reference,a.method)
    write_once(a.out/"changes.json",changes)
