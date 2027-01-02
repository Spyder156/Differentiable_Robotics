"""Causal deployment and immutable score-function traces for the three full-size arms."""
from collections import deque
import hashlib
import json
from pathlib import Path
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as model_api, pi0
from openpi_client.image_tools import resize_with_pad

from fast_restore import load as load_into
from full_model import context, make, observation, PrefixView, unit, view
from pilot_data import Transform, digest
import return_law as law


class CachedView(PrefixView):
    def __init__(self, trunk, cache):
        super().__init__(trunk, None)
        self.cache = cache

    def embed_prefix(self, obs):
        return self.cache


def kernels(graph, rest, mixed):
    @jax.jit
    def prefix(p, b):
        model = nnx.merge(graph,p,rest)
        obs = model_api.preprocess_observation(None,observation(b),train=False)
        z = context(model,b)
        cached = view(model,z).embed_prefix(obs)
        if mixed:
            features = z
        else:
            tokens, mask, _ = cached
            current = jnp.sum(tokens.astype(jnp.float32) * mask[...,None], axis=1) / jnp.maximum(jnp.sum(mask,axis=1,keepdims=True),1)
            features = jnp.repeat(current[:,None], 3, axis=1)
        return cached, features

    @jax.jit
    def propose(p, b, cached, actual_noise):
        model = nnx.merge(graph,p,rest)
        return pi0.Pi0.sample_actions(CachedView(model.trunk,cached),jax.random.key(0),observation(b),num_steps=10,noise=actual_noise)

    @jax.jit
    def clock_features(p, b, held, age):
        model = nnx.merge(graph,p,rest)
        h = context(model,b)
        elapsed = jnp.maximum(age[:,None] + jnp.array([-4,-2,0])[None,:],0)
        valid = jnp.arange(10)[None,None,:] >= elapsed[...,None]
        ordered = jnp.concatenate([jnp.where(valid[...,None],held[:,None,:,:7],0),valid[...,None]],-1)
        plan = model.queue(jnp.concatenate([ordered.reshape(len(h),3,80),elapsed[...,None]/10],-1))
        path = h + model.path(jax.nn.silu(plan+h))
        orientation = unit(model.orientation(plan[:,-1]+h[:,1]))
        return path, orientation, model.offset.value
    @jax.jit
    def reference(p,b,noise):
        model=nnx.merge(graph,p,rest);obs=observation(b)
        if not mixed:
            return model.trunk.sample_actions(jax.random.key(0),obs,num_steps=10,noise=noise)
        return pi0.Pi0.sample_actions(view(model,context(model,b)),jax.random.key(0),obs,num_steps=10,noise=noise)
    return prefix, propose, clock_features, reference


_mean = jax.jit(law.mean)
_hazard = jax.jit(law.hazard)


class NativePolicy:
    @classmethod
    def from_motor(cls, root, arm, base, head=None):
        self=cls(); self.root=Path(root); self.arm=arm; self.base=Path(base)
        self.mixed=arm in ('geometry_return','geometry_attention')
        motor=json.loads((self.base/'receipt.json').read_text())
        assert motor['mode']==('turn' if self.mixed else 'stock') and motor['full_random'] and not motor['any_pretrained_weights']
        make_split=lambda s:nnx.split(make(s,motor['mode']),nnx.Param,...)
        seed=jnp.uint32(motor['seed'])
        graph,template,_=jax.eval_shape(make_split,seed)
        rest=jax.jit(lambda s:make_split(s)[2])(seed)
        self.motor=load_into(template,self.root,self.base,motor)
        self.prefix,self.propose,self.clock,self.reference=kernels(graph,rest,self.mixed)
        self.base_sha=digest(self.base/'receipt.json')
        self.threshold=float(motor['calibration']['threshold'])
        self.head=law.initial() if head is None else head
        self.transform=Transform(self.root,json.loads((self.root/'outputs/norm.json').read_text()))
        self.record=False;self.parity_file=None;self.force_fixed_timing=False
        return self

    @classmethod
    def load(cls,snapshot,root='/workspace/libero_backend_v1',schedule=None):
        root=Path(root); snapshot=Path(snapshot); r=json.loads((snapshot/'receipt.json').read_text())
        base=root/r['base']; assert digest(base/'receipt.json')==r['base_receipt_sha256']
        head=None if r['arm']=='native' else law.load(snapshot/'law.npz')
        if head is not None:assert law.digest(head)==r['law_sha256']
        policy=cls.from_motor(root,r['arm'],base,head)
        if schedule not in (None,'fixed','fixed5','adaptive'):
            raise ValueError(f'Unknown native schedule {schedule!r}')
        if schedule in ('fixed','fixed5'):policy.force_fixed_timing=True
        if schedule=='adaptive' and not policy.mixed:raise ValueError('Fixed stock motor has no geometric timing law')
        return policy

    def reset(self,instruction,seed):
        self.instruction=instruction; self.seed=int(seed); self.buf=deque(maxlen=5)
        self.last=-1;self.spent=False;self.launch=-1;self.normal=None;self.physical=None
        self.draws=[];self.choices=[]
        self.qa_seconds=0.;self.qa_evaluations=0

    def step(self,front,wrist,q,previous,tick):
        assert tick==self.last+1
        self.last=tick
        rgb=np.stack((front,wrist));small=resize_with_pad(rgb,56,56)
        self.buf.append((small,self.transform.robot(np.asarray(q,'f'))))
        history=([self.buf[0]]*(5-len(self.buf))+list(self.buf))[::2]
        ids,mask=self.transform.prompt(self.instruction)
        b=dict(tiny=np.stack([v[0] for v in history])[None],robot=np.stack([v[1] for v in history])[None],ids=ids[None],mask=mask[None])
        phase=tick%10
        if phase==0:self.spent=False
        opening=phase==0; score=None;uniform=None;prob=None
        if 2<=phase<=8 and not self.spent:
            if not self.mixed or self.force_fixed_timing:opening=phase==5
            elif phase==8:opening=True
            else:
                path,orient,bias=self.clock(self.motor,b,self.normal[None],np.array([phase],np.int32))
                score=float(_hazard(self.head,path,orient,phase,self.threshold,bias)[0]);prob=float(jax.nn.sigmoid(score))
                uniform=np.random.default_rng(np.random.SeedSequence([self.seed,tick,1])).random()
                opening=bool(uniform<prob)
                if self.record:
                    lp=-float(np.logaddexp(0.,-score if opening else score))
                    self.choices.append((tick,self.launch,phase,np.asarray(path[0]),np.asarray(orient[0]),float(bias),opening,lp,score,prob,uniform))
            if opening:self.spent=True
        if opening:
            self.launch=tick;b['rgb']=resize_with_pad(rgb,224,224)[None]
            cached,features=(None,None) if self.arm=='native' else self.prefix(self.motor,b)
            # Native reference is the original, zero-mean Standard Normal law.
            mu=(np.zeros((1,10,32),'f') if self.arm=='native' else np.asarray(_mean(self.head,features)))
            standard=np.random.default_rng(np.random.SeedSequence([self.seed,tick])).standard_normal((1,10,32),dtype=np.float32)
            noise=standard+mu
            # Execute the original ten-Euler call graph for all policies. In particular the
            # conventional policy uses the literal upstream member, including preprocessing.
            self.normal=np.asarray(self.reference(self.motor,b,noise))[0]
            if self.parity_file is not None and not self.parity_file.exists():
                qa_start=time.monotonic()
                alternative=np.asarray(self.propose(self.motor,b,cached,noise))[0]
                delta=np.abs(alternative-self.normal)
                from pilot_data import write
                write(self.parity_file,dict(max_abs=float(delta.max()),mean_abs=float(delta.mean()),
                       exact_coordinates=int(np.sum(alternative==self.normal)),coordinates=int(delta.size),
                       base_sha=self.base_sha,sampled_noise_sha=hashlib.sha256(noise.tobytes()).hexdigest(),
                       real_source_instruction=self.instruction,tick=tick,original_ten_euler=True))
                self.qa_seconds+=time.monotonic()-qa_start;self.qa_evaluations+=1
            self.physical=self.transform.scale(self.normal[:,:7],'a',inverse=True).astype('f')
            assert self.physical.shape==(10,7) and np.isfinite(self.physical).all()
            if self.record:
                lp=-.5*float(np.sum((noise-mu)**2+np.float32(np.log(2*np.pi))))
                self.draws.append((tick,np.asarray(features[0]),noise[0].copy(),lp,float(.5*np.sum(mu*mu))))
        age=tick-self.launch
        return self.physical[age].copy(),dict(launch=opening,phase=phase,age=age,score=score,threshold=self.threshold,
                                            open_probability=prob,uniform_draw=uniform,clock_sampled=uniform is not None,
                                            plan=self.physical.copy() if opening else None)
