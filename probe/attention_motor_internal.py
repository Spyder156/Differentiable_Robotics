"""Condition the noisy suffix *before* both upstream miniature OpenPI expert blocks."""
import hashlib,json
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as model_api,pi0
from mini import D,H,P,factory
from train import unpack

ROOT=Path('/workspace/attention_internal')
ARMS=('continue','one','two')


def load_parent(seed):
    file=ROOT/'parents'/f'stock_{seed}'/'step38400.msgpack'
    byte=file.read_bytes();info=json.loads(file.with_suffix('.json').read_text())
    assert hashlib.sha256(byte).hexdigest()==info['sha256']
    graph,template,rest=nnx.split(factory(seed,'stock'),nnx.Param,...)
    return graph,unpack(byte,template),rest,info['sha256']


def initialize(seed):
    rng=np.random.default_rng(seed+7325)
    sizes={'region_query':(D+15,D),'state':(3*D+15,D),'q':(D,D),'k':(D,D),'v':(D,D),
           'selfq':(D,D),'selfk':(D,D),'selfv':(D,D),'memory':(D,D),'write':(D,D),'readout':(D,32)}
    return {k:jnp.array(np.zeros(s,'f') if k in ('write','readout') else
                        rng.normal(0,1/np.sqrt(s[0]),s).astype('f')) for k,s in sizes.items()}


def unit(x):
    return x*jax.lax.rsqrt(jnp.maximum(1e-7,jnp.square(x).sum(-1,keepdims=True)))


def contexts(base,weights,spatial,q,prev,ids,mask,mode):
    # Observations are emitted independently at their own native tick. The upstream
    # tokenizer's state-conditioned prompt is identical to the warm parent.
    b,t=ids.shape[:2]
    text=base.pi.PaliGemma.llm(ids.reshape(-1,P),method='embed').reshape(b,t,P,D)
    goal=(text*mask[...,None]).sum(2)/jnp.maximum(1,mask.sum(2,keepdims=True))
    robot=jnp.concatenate((q,prev,goal),-1)
    query=robot@weights['region_query']
    att=jax.nn.softmax((spatial*query[:,:,None,None]).sum(-1)/np.sqrt(D),axis=-1)
    visual=(spatial*att[...,None]).sum(-2).reshape(b,t,2*D)
    path=jnp.tanh(jnp.concatenate((visual,robot),-1)@weights['state'])
    signed=unit(path[:,-1]-path[:,-2])-unit(path[:,-2]-path[:,-3])
    if mode=='continue':
        path=jnp.broadcast_to(path[:,-1:],path.shape);signed=jnp.zeros_like(signed)
    elif mode=='erase':signed=jnp.zeros_like(signed)
    memory=jnp.concatenate((path,signed[:,None]),1)
    prefix=jnp.concatenate((spatial[:,-1].reshape(b,32,D),text[:,-1]),1)
    present=jnp.concatenate((jnp.ones((b,32),bool),mask[:,-1]),1)
    return prefix,present,memory


def velocity(base,w,prefix,mask,memory,noisy,time,passes):
    observation=model_api.Observation(images={},image_masks={},state=jnp.zeros((len(noisy),32)))
    suffix,s_mask,s_ar,cond=base.pi.embed_suffix(observation,noisy,time)
    original=suffix[:,-H:].astype(jnp.float32); h=original
    k,v=memory@w['k'],memory@w['v']
    autoreg=jnp.tril(jnp.ones((H,H),bool))
    for _ in range(passes):
        alpha=jax.nn.softmax((h@w['q'])@k.swapaxes(-1,-2)/np.sqrt(D),-1)
        mix=h+alpha@v
        score=(mix@w['selfq'])@(mix@w['selfk']).swapaxes(-1,-2)/np.sqrt(D)
        peer=jax.nn.softmax(jnp.where(autoreg,score,-1.e5),-1)@(mix@w['selfv'])
        h=h+jnp.tanh((mix+peer)@w['memory'])
    delta=(h-original)@w['write']
    suffix=suffix.at[:,-H:].add(delta.astype(suffix.dtype))
    present=jnp.concatenate((mask,s_mask),1)
    flags=jnp.concatenate((jnp.zeros(mask.shape[1],bool),s_ar))
    _,out=base.pi.PaliGemma.llm([prefix,suffix],mask=pi0.make_attn_mask(present,flags),
            positions=jnp.cumsum(present,axis=1)-1,adarms_cond=[None,cond])[0]
    hidden=out[:,-H:]
    return base.pi.action_out_proj(hidden).astype(jnp.float32)+hidden.astype(jnp.float32)@w['readout']


def sample(base,w,prefix,mask,memory,noise,passes):
    def body(i,x):
        t=jnp.full((len(x),),1-i/4,jnp.float32)
        return x-velocity(base,w,prefix,mask,memory,x,t,passes)/4
    return jax.lax.fori_loop(0,4,body,noise)


class NativePolicy:
    def __init__(self,seed,arm,override=None):
        graph,basep,rest,parent_sha=load_parent(seed)
        mode=arm if override!='erase' else 'erase'
        depth=int(override) if isinstance(override,int) else 2 if arm=='two' else 1
        path=ROOT/'fits'/f'{arm}_{seed}.npz'
        if arm=='parent':
            w=initialize(seed);self.receipt={'sha256':parent_sha}
        else:
            self.receipt=json.loads(path.with_suffix('.json').read_text())
            assert hashlib.sha256(path.read_bytes()).hexdigest()==self.receipt['sha256']
            with np.load(path) as z:w={k:jnp.array(z[k]) for k in z.files}
        self.mode='stock';self.params=(basep,w)
        self.vision=jax.jit(lambda p,img:nnx.merge(graph,p[0],rest).spatial(img))
        def mix(p,v,q,prev,ids,mask,held,age):
            prefix,valid,mem=contexts(nnx.merge(graph,p[0],rest),p[1],v,q,prev,ids,mask,mode)
            return jnp.concatenate((prefix,mem),1),valid,mem[:,-1],jnp.zeros(len(q))
        self.mix=jax.jit(mix)
        def motor(p,packed,mask,eps):
            base=nnx.merge(graph,p[0],rest)
            prefix,mem=packed[:,:32+P],packed[:,32+P:]
            return base.sample(prefix,mask,eps,4) if arm=='parent' else sample(base,p[1],prefix,mask,mem,eps,depth)
        self.motor=jax.jit(motor)
