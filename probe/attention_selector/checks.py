"""Functional checks of vector geometry and causal budget accounting. No research outcomes."""
import numpy as np

from features import path_change, online_budget, top, ReturnModel
from runtime import pack, unpack


def main():
    rng=np.random.default_rng(20261231)
    z=rng.normal(size=(12,3,96))
    assert np.allclose(path_change((z+17.)*11.),path_change(z))
    assert np.allclose(path_change(z)*-1.,path_change(-z))
    r,_=np.linalg.qr(rng.normal(size=(96,96)))
    assert np.allclose(path_change(z@r),path_change(z)@r)
    assert np.allclose(path_change(z[:,::-1]),path_change(z))
    assert not path_change(np.repeat(z[:,:1],3,axis=1)).any()
    z2=z.copy();z2[:,1]=z2[:,0];assert not path_change(z2).any()
    assert np.allclose(path_change([[0.,0.],[1.,0.],[1.,1.]]),[-1.,1.])
    ids=np.array([f"fixture-{i}" for i in range(12)]);scores=rng.uniform(size=12)
    for rate in (.25,.5,.75):
        assert top(scores,ids,rate).sum()==round(rate*len(ids))
        assert online_budget(scores,ids,rate,.6).sum()==round(rate*len(ids))
        mask=np.ones(len(ids),bool);mask[3:8]=False
        allocated=online_budget(scores,ids,rate,.6,mask)
        assert not allocated[~mask].any() and allocated.sum()<=round(rate*len(ids))
    from features import hashes
    order=np.argsort(hashes(ids,"physical-enrollment-order-1"))
    each=online_budget(scores,ids,.5,.6)
    for i in range(1,len(order)):
        changed=scores.copy();changed[order[i:]]=10-scores[order[i:]]
        assert np.array_equal(each[order[:i]],online_budget(changed,ids,.5,.6)[order[:i]])
    x=dict(z_obs=z,h=rng.normal(size=(12,10,96)),robot=rng.normal(size=(12,15)),
           plan=rng.normal(size=(12,10,7)),tick=np.arange(12),age=np.full(12,4))
    for mode in ("turn","latest","history","planned_turn","bend","robot_plan","schedule"):
        m=ReturnModel(mode,1).fit(x,np.zeros(12))
        assert not m.predict(x).any()
        a=ReturnModel(mode,1).fit(x,np.arange(12)%3-1)
        state={mode+"__refresh__"+k:v for k,v in pack(a).items()}
        b=unpack(state,mode,"refresh")
        assert np.array_equal(a.predict(x),b.predict(x))
    print("Passed geometry invariance, zero-tangent, no-future budget, zero-reward and serialization tests.")


if __name__=="__main__":main()
