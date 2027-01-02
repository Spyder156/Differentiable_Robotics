"""Independent finite-difference identities for the whole-episode score objective (no fitting)."""
import math,itertools,json
from pathlib import Path
import numpy as np
def calc(theta):
    # Four documented possible realized paths, all initially carry an ACT stochastic choice,
    # then optionally end the first chunk or stay; the second chunk if renewed issues a draw.
    # Bernoulli analog has an exactly enumerable expected native terminal success.
    s=1/(1+np.exp(-theta))
    ex=0.;pg=np.zeros_like(theta);masses=0.
    for first,renew in itertools.product(range(2),repeat=2):
        for second in (range(2) if renew else (None,)):
            samples=[first,renew]+([second] if renew else [])
            mass=np.prod([s[j] if a else 1-s[j] for j,a in enumerate(samples)])
            success=(first==1 and not renew) or (first==0 and renew and second==1)
            reward=1 if success else -1
            grad=np.zeros_like(theta)
            for j,a in enumerate(samples):grad[j]=a-s[j]
            # renew/continue attaches to the first chunk; a second stochastic action
            # receives exactly the same episode coefficient when it exists.
            if not renew:assert len(samples)==2
            ex+=mass*reward;pg+=mass*reward*grad;masses+=mass
    assert abs(masses-1)<1e-12;return ex,pg
if __name__=='__main__':
    t=np.array([-.2,.6,.25]);h=1e-5;x,g=calc(t)
    finite=np.array([(calc(t+h*np.eye(3)[j])[0]-calc(t-h*np.eye(3)[j])[0])/(2*h) for j in range(3)])
    e=float(np.abs(finite-g).max());assert e<1e-9
    print(json.dumps(dict(analytic=g.tolist(),finite_difference=finite.tolist(),max_error=e,expected_signed_return=x,scope='enumerable two-chunk identity; native checks separately use actual 32D Gaussian and 512D attention')) )
