"""Scaled upstream OpenPI motor and the common causal timing extension."""
from unittest.mock import patch

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from openpi.models import model as model_api, pi0, pi0_config, siglip

D=64
H=10
T=5
P=96
MODES=("stock","stock_matched","mixed_fixed","direct","turn")


def norm(x):
    return x*jax.lax.rsqrt(jnp.maximum(jnp.square(x).sum(-1,keepdims=True),1.e-10))


def factory(seed,mode):
    cfg=pi0_config.Pi0Config(pi05=True,paligemma_variant="dummy",action_expert_variant="dummy",
                             action_dim=32,action_horizon=H,max_token_len=P,dtype="bfloat16")
    usual=siglip.Module
    def scaled(*args,**kw):
        kw.update(variant="mu/16",width=D,depth=2,num_heads=4,mlp_dim=192)
        return usual(*args,**kw)
    # Restrict the configuration substitution to object construction. All forward calls
    # below use the unchanged upstream modules and parameterization.
    with patch.object(siglip,"Module",scaled),patch.object(model_api,"IMAGE_RESOLUTION",(64,64)):
        motor=cfg.create(jax.random.key(seed))
    return Mini(motor,mode,nnx.Rngs(seed+916))


class Mini(nnx.Module):
    def __init__(self,motor,mode,rngs):
        self.pi=motor;self.mode=mode
        self.physical=nnx.Linear(D+15,D,rngs=rngs)
        self.eyes=nnx.Linear(D,2*D,rngs=rngs)
        self.integrate=nnx.Linear(3*D,D,rngs=rngs)
        self.qkv=nnx.Linear(D,3*D,rngs=rngs)
        self.transition=nnx.Linear(D,D,rngs=rngs)
        self.queue=nnx.Linear(H*8+1,D,rngs=rngs)
        self.bend=nnx.Linear(2*D,D,rngs=rngs)
        self.orientation=nnx.Linear(2*D,D,rngs=rngs)

    def spatial(self,rgb):
        dims=rgb.shape[:-3]
        x=rgb.reshape(-1,64,64,3).astype(jnp.float32)/127.5-1
        patches,_=self.pi.PaliGemma.img(x,train=False)
        return patches.reshape(*dims,16,D)

    def encode(self,spatial,q,previous,ids,valid):
        b,t=ids.shape[:2]
        tokens=self.pi.PaliGemma.llm(ids.reshape(-1,P),method="embed").reshape(b,t,P,D)
        instruction=(tokens.astype(jnp.float32)*valid[...,None]).sum(-2)/jnp.maximum(valid.sum(-1,keepdims=True),1)
        robot=jax.nn.silu(self.physical(jnp.concatenate((q,previous,instruction),-1)))
        eye=self.eyes(robot).reshape(b,t,2,1,D)
        alpha=jax.nn.softmax((spatial*eye).sum(-1)/(D**.5),axis=-1)
        read=(alpha[...,None]*spatial).sum(-2).reshape(b,t,2*D)
        x=robot+self.integrate(jnp.concatenate((robot,read),-1))
        query,key,val=jnp.split(self.qkv(x),3,axis=-1)
        attention=query@jnp.swapaxes(key,-1,-2)/(D**.5)
        attention=jax.nn.softmax(jnp.where(jnp.tril(jnp.ones((t,t),bool)),attention,-1.e4),axis=-1)
        h=x+self.transition(attention@val)
        prefix=jnp.concatenate((spatial[:,-1].reshape(b,32,D),tokens[:,-1]),axis=1)
        mask=jnp.concatenate((jnp.ones((b,32),bool),valid[:,-1]),axis=1)
        if self.mode not in ("stock","stock_matched"):
            prefix=jnp.concatenate((prefix,h[:,-1:]),axis=1)
            mask=jnp.concatenate((mask,jnp.ones((b,1),bool)),axis=1)
        return prefix,mask,h

    def velocity(self,prefix,mask,x,t):
        dummy=model_api.Observation(images={},image_masks={},state=jnp.zeros((len(x),32)))
        suffix,s_mask,s_ar,cond=self.pi.embed_suffix(dummy,x,t)
        flags=jnp.concatenate((jnp.zeros(mask.shape[1],bool),s_ar))
        present=jnp.concatenate((mask,s_mask),axis=1)
        _,out=self.pi.PaliGemma.llm([prefix,suffix],mask=pi0.make_attn_mask(present,flags),
                positions=jnp.cumsum(present,axis=1)-1,adarms_cond=[None,cond])[0]
        return self.pi.action_out_proj(out[:,-H:]).astype(jnp.float32)

    def sample(self,prefix,mask,noise,n):
        def body(i,x):
            time=jnp.full((len(x),),1.-i/n,jnp.float32)
            return x-self.velocity(prefix,mask,x,time)/n
        return jax.lax.fori_loop(0,n,body,noise)

    def score(self,h,forecast,age):
        at=jnp.maximum(age[:,None]+jnp.array([-4,-2,0])[None,:],0)
        present=jnp.arange(H)[None,None,:]>=at[...,None]
        actions=jnp.concatenate((forecast[:,None,:,:7]*present[...,None],present[...,None]),axis=-1)
        queue=jax.nn.silu(self.queue(jnp.concatenate((actions.reshape(len(h),3,H*8),at[...,None]/H),-1)))
        state=h[:,-3:];context=jnp.concatenate((state,queue),-1)
        path=state+self.bend(jax.nn.silu(context))
        direction=norm(self.orientation(context[:,-1]))
        if self.mode=="turn":
            tangent=norm(path[:,1:]-path[:,:-1]);evidence=tangent[:,1]-tangent[:,0]
        else:evidence=norm(path[:,-1])
        return 5*(evidence*direction).sum(-1)+.18*(age-8)

