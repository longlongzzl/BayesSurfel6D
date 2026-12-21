"""Executable metric invariants for the matched protocol."""
from benchmarks.matched_score import auc,stats,paired,errors_for
import numpy as np
assert auc([0,.1,1]) == (100/3,100/3) or np.allclose(auc([0,.1,1]),[100/3]*2)
assert np.allclose(auc([.02,.05]),[65,90])
assert auc([.11,.2])==(0,0)
r=paired(np.ones(11))
assert abs(r['p']-1/1024)<1e-8 and r['ci']==[1.,1.]
idx=np.arange(20)
gt=np.tile(np.eye(4),(len(idx),1,1))
p=gt.copy();p[:,1,3]=.4;p[5,1,3]+=.15;p[11]=np.nan
v=np.array([[0.,0,0],[.01,0.,0.],[0,0,.02]])
d=errors_for(v,idx,gt,p)
s=stats(idx,d)
print(s)
assert s["missed"]==1 and s["pose5"]==90. and abs(s["adds"]-90)<1.e-5
assert s["turn_pairs"]==19 and np.isclose(s["turn10"],100*17/19)
print("ok")
