"""Run sensor-causality and signed-direction checks on actual source batches and parameters."""
import jax
import jax.numpy as jnp
import numpy as np
import flax.nnx as nnx
from full_model import D,context,signed_signal,unit


def signed_software_test():
    rng=np.random.default_rng(3104)
    c,a,b=[jnp.asarray(rng.normal(size=(1,D)),dtype=jnp.float32) for _ in range(3)]
    reference=unit(b-a)
    def energy(left,middle,right):
        return float((reference*signed_signal(jnp.stack([left,middle,right],1))).sum())
    authentic=energy(c-a,c,c+b);reversed_change=energy(c-b,c,c+a)
    neutral=energy(c,c,c)
    assert authentic>0 and abs(authentic+reversed_change)<1.e-5 and neutral==0.
    return dict(controlled_signed_logits=[authentic,reversed_change],stationary=neutral,
                dimensions=D,scope='functional direction test, not native performance')


def history_test(graph,rest,p,b):
    def run(weights,batch):return context(nnx.merge(graph,weights,rest),batch)
    test=jax.jit(run)
    a=np.asarray(test(p,b))
    altered=b.copy();altered['tiny']=b['tiny'].copy();altered['tiny'][:,-1]=255-altered['tiny'][:,-1]
    ab=np.asarray(test(p,altered))
    err=float(np.max(abs(a[:,:2]-ab[:,:2])));change=float(np.max(abs(a[:,-1]-ab[:,-1])))
    assert err<1.e-5 and change>1.e-5
    return dict(actual_source_prefix_future_error=err,actual_current_image_change=change,**signed_software_test())
