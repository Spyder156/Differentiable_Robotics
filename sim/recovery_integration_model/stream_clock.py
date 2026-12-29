"""Live matched clock. Only completed sensor observations and previously committed plans enter."""
from collections import deque

import numpy as np
import torch

from gate import Gate


def array(x,dtype):
    if isinstance(x,torch.Tensor):x=x.detach().cpu().numpy()
    return np.asarray(x,dtype=dtype)


def held_suffix(plan,launch,tick):
    out=np.zeros((20,9),"f");age=0
    if plan is not None and launch is not None:
        age=int(tick)-int(launch)
        if age<=0:raise ValueError("A held proposal must have been issued before this observed tick.")
        proposal=array(plan,"f").reshape(20,7);left=max(0,20-age)
        if left:
            out[:left,:7]=proposal[age:];out[:left,7]=1
            out[:min(left,max(0,10-age)),8]=1
    return out,age


@torch.inference_mode()
def emitted(actor,z,q,prev,ticks,language):
    device=next(actor.parameters()).device
    inputs=[torch.as_tensor(np.ascontiguousarray(x),device=device) for x in (z,q,prev,ticks)]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        latest=actor.mix(inputs[0].float(),inputs[1].float(),inputs[2].float(),inputs[3].long(),
                         language.reshape(1,512).to(device).float().expand(9,-1))[:,-1]
    return latest.float().cpu()


class LiveClock:
    def __init__(self,ensemble,original_bidi_actor,language):
        self.heads=ensemble;self.actor=original_bidi_actor
        self.language=torch.as_tensor(array(language,"f").reshape(1,512))
        self.history=deque(maxlen=20)

    @classmethod
    def from_file(cls,path,original_bidi_actor,language,family="act_query",name="signed"):
        torch.backends.mha.set_fastpath_enabled(False)
        ck=torch.load(path,map_location="cpu",weights_only=True)
        ensemble=[]
        for params in ck["models"][family][name]:
            m=Gate(name,ck["norm"]).eval();m.load_state_dict(params);ensemble.append(m)
        return cls(ensemble,original_bidi_actor.eval(),language)

    def fork(self,language=None):
        """Fresh, independent environment history; immutable network weights shared."""
        return type(self)(self.heads,self.actor,self.language if language is None else language)

    def observe(self,z,q,prev,tick,held_plan=None,held_since=None):
        tick=int(tick)
        if self.history and tick!=self.history[-1][3]+1:raise ValueError("Send each measured tick exactly once.")
        queue,age=held_suffix(held_plan,held_since,tick)
        self.history.append((array(z,"f2").reshape(2304).copy(),array(q,"f").reshape(8).copy(),
                             array(prev,"f").reshape(7).copy(),tick,queue,age))

    @torch.inference_mode()
    def raw(self):
        if not self.history:raise ValueError("Observe the current tick first.")
        records=list(self.history);records=[records[0]]*(20-len(records))+records
        z,q,prev,ticks,plans,ages=map(np.stack,zip(*records))
        ix=np.arange(9)[:,None]+np.arange(12)
        h=emitted(self.actor,z[ix],q[ix],prev[ix],ticks[ix],self.language)
        return h[None],torch.from_numpy(plans[-9:])[None],torch.from_numpy(ages[-9:].astype("f"))[None],self.language

    @torch.inference_mode()
    def score(self):
        tensors=self.raw()
        vals=[float(m(*tensors))for m in self.heads]
        mean=float(torch.tensor(vals,dtype=torch.float32).mean())
        return dict(utility=mean,per_seed=vals,request=mean>0)
