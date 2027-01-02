"""Load an actual full-size snapshot and emit ordered native actions through the official sampler."""
from collections import deque
import hashlib
import json
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import pi0
from openpi_client.image_tools import resize_with_pad

from checkpoint import load_into
from full_model import H,context,make,observation,view
from pilot_data import ROOT,Transform


def kernels(graph,rest):
    def predict(p,b,eps):
        model=nnx.merge(graph,p,rest);z=context(model,b);obs=observation(b)
        return pi0.Pi0.sample_actions(view(model,z),jax.random.key(0),obs,num_steps=10,noise=eps)
    def scores(p,b,queue,ages):
        model=nnx.merge(graph,p,rest)
        return model.opening(context(model,b),queue,ages)
    return jax.jit(predict),jax.jit(scores)


def calibrate(bank,params,predict,score,seed):
    rng=np.random.default_rng(9527)
    pick=sorted(bank.groups['validation'],key=lambda e:hashlib.sha256(f'phase-v1/{e}'.encode()).digest())
    all_logits=[];rows=[]
    for eid in pick[:8]:
        t=int(rng.integers(0,len(bank.actions[eid])-18));windows=[bank.window(eid,t+i) for i in [0,2,3,4,5,6,7]]
        batch={k:np.stack([x[k] for x in windows]) for k in ('rgb','tiny','robot','ids','mask')}
        old={k:v[:1] for k,v in batch.items()};future={k:v[1:] for k,v in batch.items()}
        eps=rng.standard_normal((1,H,32),dtype=np.float32)
        plan=predict(params,old,eps)
        values=np.asarray(score(params,future,jnp.repeat(plan,6,0),np.arange(2,8,dtype=np.int32)))
        np.testing.assert_equal(np.isfinite(values),True)
        rows.append([eid,t]);all_logits.append(values)
    logits=np.stack(all_logits);levels=np.unique(np.r_[-1.e12,logits.flatten(),1.e12])
    def phases(cut):return np.array([next((j for j,v in enumerate(row,2) if v>cut),8) for row in logits])
    cut=min(levels,key=lambda a:(abs(phases(a).mean()-5),abs(a)))
    return dict(threshold=float(cut),n=len(rows),windows=rows,source_mean_phase=float(phases(cut).mean()),target_phase=5,
                genuine_old_10_euler_queues=True,scores=logits.tolist())


class NativePolicy:
    @classmethod
    def load(cls,snapshot,root=ROOT,schedule=None):
        self=cls();self.root=Path(root);p=Path(snapshot);receipt=json.loads((p/'receipt.json').read_text())
        self.mode=receipt['mode'];self.schedule=schedule or ('adaptive' if self.mode in ('turn','direct') else 'fixed')
        assert self.schedule in ('adaptive','fixed') and (self.schedule=='fixed' or self.mode in ('turn','direct'))
        seed=receipt['seed'];make_split=lambda s:nnx.split(make(s,self.mode),nnx.Param,...)
        graph,template,_=jax.eval_shape(make_split,jnp.uint32(seed))
        rest=jax.jit(lambda s:make_split(s)[2])(jnp.uint32(seed))
        self.params=load_into(template,self.root,p,receipt)
        self.predict,self.score=kernels(graph,rest);self.threshold=receipt['calibration']['threshold']
        self.transforms=Transform(self.root,json.loads((self.root/'outputs/norm.json').read_text()))
        self.checkpoint=receipt['draw_digest'];return self

    def reset(self,instruction,seed):
        self.instruction=instruction;self.seed=int(seed);self.buf=deque(maxlen=5)
        self.last=-1;self.spent=False;self.launch=None;self.normal=None;self.physical=None

    def step(self,front,wrist,q,previous,tick):
        assert tick==self.last+1;self.last=tick
        rgb=np.stack([front,wrist]);small=resize_with_pad(rgb,56,56)
        self.buf.append((small,self.transforms.robot(np.asarray(q,'f'),np.asarray(previous,'f'))))
        h=([self.buf[0]]*(5-len(self.buf))+list(self.buf))[::2];ids,mask=self.transforms.prompt(self.instruction)
        b=dict(tiny=np.stack([v[0] for v in h])[None],robot=np.stack([v[1] for v in h])[None],ids=ids[None],mask=mask[None])
        phase=tick%10
        if phase==0:self.spent=False
        launch=phase==0;value=None
        if not self.spent and 2<=phase<=8:
            if self.schedule=='fixed':launch=phase==5
            elif phase==8:launch=True
            else:
                value=float(self.score(self.params,b,self.normal[None],np.array([phase],'int32'))[0])
                launch=value>self.threshold
            if launch:self.spent=True
        if launch:
            self.launch=tick
            # Common flow draw at equal physical start, independent of scheduler or training arm.
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,tick]))
            eps=rng.standard_normal((1,10,32),dtype=np.float32)
            b['rgb']=resize_with_pad(rgb,224,224)[None]
            self.normal=np.asarray(self.predict(self.params,b,eps))[0]
            self.physical=self.transforms.scale(self.normal[:,:7],'a',inverse=True).astype('f')
            assert self.physical.shape==(10,7) and np.isfinite(self.physical).all()
        age=tick-self.launch
        return self.physical[age].copy(),dict(launch=launch,phase=phase,age=age,score=value,
                    threshold=self.threshold,plan=self.physical.copy() if launch else None)
