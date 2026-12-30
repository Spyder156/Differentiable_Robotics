"""Check stock OpenPI's issued training loss and motor derivative on an actual paired source batch."""
import json
from unittest.mock import patch

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as model_api

from bank import Bank,ROOT
from mini import H,factory
from train import loss,unpack


def main():
    bank=Bank()
    batch=jax.tree.map(jnp.asarray,bank.batch(np.random.default_rng(73012),2))
    (rgb,q,previous,ids,valid),target,age,eps,tau=batch
    noise=jnp.concatenate((eps[:,:H],eps[jnp.arange(len(age))[:,None],age[:,None]+jnp.arange(H)]))
    times=jnp.tile(tau,2)
    images={key:rgb[:,-1,i].astype(jnp.float32)/127.5-1 for i,key in enumerate(("base_0_rgb","left_wrist_0_rgb"))}
    obs=model_api.Observation(images=images,image_masks={k:jnp.ones(len(target),bool) for k in images},
                              state=jnp.zeros((len(target),32)),tokenized_prompt=ids[:,-1],tokenized_prompt_mask=valid[:,-1])
    m=factory(11,"stock")
    graph,initial,rest=nnx.split(m,nnx.Param,...)
    params=unpack((ROOT/"runs/stock_11/step2400.msgpack").read_bytes(),initial)
    def native(p):
        motor=nnx.merge(graph,p,rest).pi
        # Feed OpenPI the precise normal draws and beta samples used by both correlated forecast windows.
        normal=jax.random.normal
        def shared_normal(key,shape,*args,**kwargs):
            return noise if tuple(shape)==noise.shape and not args and not kwargs else normal(key,shape,*args,**kwargs)
        with patch.object(model_api,"preprocess_observation",lambda key,x,**kw:x), \
             patch.object(jax.random,"normal",shared_normal), \
             patch.object(jax.random,"beta",lambda key,a,b,shape:(times-.001)/.999):
            return jnp.mean(motor.compute_loss(jax.random.key(1182),obs,target))
    def trained(p):
        return loss(nnx.merge(graph,p,rest),batch,jnp.zeros(H),True)[0]
    def measure(fn):
        value,grad=jax.jit(jax.value_and_grad(fn))(params)
        return float(value),jax.device_get(grad.to_pure_dict()["pi"]["action_out_proj"])
    value_a,grad_a=measure(native)
    value_b,grad_b=measure(trained)
    diff={k:float(np.max(np.abs(grad_a[k]-grad_b[k]))) for k in grad_a}
    rec=dict(upstream_loss=value_a,trained_loss=value_b,absolute_loss_difference=abs(value_a-value_b),
             action_output_gradient_max_absolute_difference=diff,
             sample="Two actual source examples and both related launch windows per example at seed11 step2400",
             conditions="Matching normalized images and physical actions, prompt and state, interpolation time, and stochastic flow noise. No image augmentation in either path.")
    print(rec,flush=True)
    assert abs(value_a-value_b)<1.e-4 and max(diff.values())<2.e-3
    (ROOT/"loss_parity.json").write_text(json.dumps(rec,indent=2)+"\n")


if __name__=="__main__":main()

