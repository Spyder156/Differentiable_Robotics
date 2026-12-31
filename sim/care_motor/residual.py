"""Causal zero-write residual on a previously trained OpenPI policy."""
from flax import nnx
import jax
import jax.numpy as jnp
from mini import D, H, factory


class Residual(nnx.Module):
    def __init__(self, seed, arm):
        self.base = factory(seed, 'stock')
        self.arm = arm
        rng = nnx.Rngs(seed+621)
        self.queue = nnx.Linear(2*7+1, D, rngs=rng)
        self.comb = nnx.Linear(2*D, D, rngs=rng)
        self.write = nnx.Linear(D, 2*D, kernel_init=nnx.initializers.zeros_init(),
                                bias_init=nnx.initializers.zeros_init(),rngs=rng)
        self.predict = nnx.Linear(D+4*7, 2*16+8, rngs=rng)

    def encode(self, spatial, q, delta, ids, mask, held, age):
        prefix,valid,history = self.base.encode(spatial,q,delta,ids,mask)
        keep = (age>0)[:,None]
        queued = jnp.where(keep,held[:,-2:,:7].reshape(len(age),14),0)
        memory = jax.nn.silu(self.queue(jnp.concatenate([queued,keep],axis=-1)))
        state = history[:,-1] + jax.nn.silu(self.comb(jnp.concatenate([history[:,-1],memory],-1)))
        if self.arm != 'stock':
            # Write into the original 16 tokens of each camera; no extra prefix token.
            residual = self.write(state).reshape(len(age),2,1,D)
            adjusted = prefix[:,:32].reshape(len(age),2,16,D) + residual.astype(prefix.dtype)
            prefix = prefix.at[:,:32].set(adjusted.reshape(len(age),32,D))
        return prefix,valid,state

    def forecast(self,state,plan):
        return self.predict(jnp.concatenate([state,plan[:,:4,:7].reshape(len(state),28)],-1))
