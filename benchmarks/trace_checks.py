"""Tests of the untruncated floating control, including its two consumers."""
import json

import numpy as np
import torch

from benchmarks import complete_checks as cc
from benchmarks.trace_capacity import Traced


class TestLists:
    """Inject the same known order into both float kernels without projection."""
    def __init__(self,base,k,wide):
        self.operator = Traced(base,k,"wide" if wide else "native")
        self.wide = wide

    def __getattr__(self,name):
        return getattr(self.operator,name)

    def apply(self,p,c,l,k,n,tx,ty,s):
        if self.wide:
            values = torch.arange(4096,dtype=torch.int32,device="cuda").reshape(1,1,4096)
            self.operator.pages = {l.data_ptr():values.expand(k,1,4096).contiguous()}

    def launch(self,fn,grid,block,args,s):
        self.operator.stage(args,s,(fn,grid,block))

    def totals(self):
        return self.operator.core.totals()


def run():
    ops = cc.BayesSurfelV15CUDA.get()
    rng = np.random.default_rng(91255)
    equal = changed = birth = 0
    error = 0.
    for k in (1,3):
        op = TestLists(ops,k,True)
        prior = TestLists(ops,k,False)
        for n in cc.WIDTHS:
            projected = cc.records(k,n,rng)
            projected[:,:,6] *= min(1.,60./n)
            ref = cc.host_alpha(projected)
            full = cc.likelihood(op,cc.packed(op,projected))
            limited = cc.likelihood(prior,cc.packed(prior,projected))
            delta = float(np.abs(full[2]-ref).max())
            if delta>1.e-5:
                raise ValueError(f"float control alpha {n} {delta}")
            error = max(error,delta)
            if n<=128:
                if not cc.equal(full,limited):
                    raise ValueError("shared-memory path changed")
                equal+=1
            elif not cc.equal(full,limited):
                changed+=1
            if k==1:
                assert cc.births(op,projected,None)==4
                for slot in (0,n//2,n-1):
                    assert cc.births(op,projected,slot)==0
                    birth+=1
    assert equal and changed and birth
    return dict(identical_small=equal,changed_overflow=changed,birth=birth,max_opacity_error=error)


if __name__=="__main__":
    print(json.dumps(run()))
