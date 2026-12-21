"""Analytic checks on the paired-order risk diagnostics. No data files are needed."""
import numpy as np
from benchmarks.order_risk import anchors,disagreement,rank_scores,retain,risks,LEVELS


def invalid(f,*args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError("invalid case was accepted")


def main():
    depth = np.array([[0.,1.,2.],[1.,np.nan,2.]])
    K = np.eye(3)
    a = anchors(depth,K,None,{1:np.ones_like(depth),0:depth==1})
    np.testing.assert_allclose(a,[[.5,.5,1.],[2.5,.5,1.5]])
    b = anchors(depth,K,(1.5,0,2.,1.),{})
    np.testing.assert_allclose(b,[[4.,1.,2.]])
    invalid(anchors,depth,K,None,{1:depth>0.})
    invalid(anchors,depth,K,None,{0:depth==0.})
    invalid(anchors,depth,K,(0,0,1,1),{0:depth==1})
    p = np.tile(np.eye(4),(11,2,1,1))
    q = p.copy()
    q[2,0,0,3] += .01
    q[5,1,1,3] -= .02
    rad = np.deg2rad(5.)
    c,s = np.cos(rad),np.sin(rad)
    q[7,1,:2,:2] = [[c,-s],[s,c]]
    q[7,1,:3,3] = a[1]-q[7,1,:3,:3]@a[1]
    r = disagreement(q,p,a)
    np.testing.assert_allclose(r[[2,5,7],[0,1,1]],[1.,2.,1.])
    assert np.count_nonzero(r)==3
    invalid(disagreement,q,p[:-1],a)
    state = np.zeros((11,2))
    before = rank_scores(q,p,q,p,q,state,a)
    q[7:,:,0,3] = .9
    after = rank_scores(q,p,q,p,q,state,a)
    for k in before:
        np.testing.assert_array_equal(before[k][:7],after[k][:7])
    invalid(rank_scores,q,p,q,p,q,state+3,a)
    np.testing.assert_allclose(retain([1,1,2,3,3],80),[1,1,1,.5,.5])
    rng = np.random.default_rng(728)
    checks = 0
    for n in range(1,240):
        values = rng.integers(0,5,n)
        errors = rng.integers(0,2,n)
        order = rng.permutation(n)
        for level in LEVELS:
            w = retain(values,level)
            assert np.isclose(w.sum(),n*level/100.)
            np.testing.assert_array_equal(w[order],retain(values[order],level))
            assert np.isclose(retain(np.zeros(n),level)@errors,errors.sum()*level/100.)
            checks += 1
    s = {k:v[:,0] for k,v in before.items()}
    demo = risks(s,np.arange(11)!=2)
    assert demo["order_80"]==0 and np.isclose(demo["state_80"],100./11)
    assert demo["gate_coverage"]==100.
    print("passed",checks,"retention draws, causal, anchor and unit examples")


if __name__=="__main__":
    main()
