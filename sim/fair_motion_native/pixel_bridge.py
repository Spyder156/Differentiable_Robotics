"""Fresh task policy on arrived RGB. Only donor durations may cross episodes."""
import json
import math
import re

import numpy as np
import torch
from pixel_actor import MAX_AGE, MIN_AGE, PixelPolicy, resize_rgb
import torch.nn.functional as F


class Language:
    def __init__(self, inputs):
        with np.load(inputs/"text_clip.npz") as f:
            pooled=(f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None]
        self.language=torch.as_tensor(pooled,device="cuda",dtype=torch.float32)
        self.ids={self.clean(v):int(k) for k,v in json.loads((inputs/"tasks.json").read_text()).items()}

    @staticmethod
    def clean(s):
        return re.sub("[^a-z0-9 ]","",s.lower()).strip()


def pixel_assets(root,model_path):
    actor=PixelPolicy.load(model_path,"cuda").model
    return actor,Language(root/"inputs")


class FreePolicy:
    def __init__(self, model, clock, donor):
        self.inner=PixelPolicy(model,"cuda")
        self.clock=clock
        if clock in ("source_mean","source_shuffle"):
            from source_cadence import pattern
            self.pattern=pattern(donor)
        else:
            self.pattern=donor["durations"] if donor else []
        if clock=="rotated":
            k=max(1,len(self.pattern)//2)%len(self.pattern)
            self.pattern=self.pattern[k:]+self.pattern[:k]
        assert all(MIN_AGE<=d<=MAX_AGE for d in self.pattern)
        self.count=0
        self.next=0

    @torch.inference_mode()
    def step(self,front,wrist,q,prev,lang,tick):
        force=None if self.clock=="live" else tick==self.next
        model=self.inner.model
        images=[torch.as_tensor(resize_rgb(v),device=self.inner.device)[None] for v in (front,wrist)]
        f,w=model.frame_tokens(*images)
        captures={}
        hooks=[]
        if self.clock=="live" and model.mode in ("turn","direct") and self.inner.held is not None:
            old_age=tick-self.inner.launch_tick
            if MIN_AGE<=old_age<MAX_AGE:
                def get_surface(module,args,out):
                    captures["surface"]=args[0][...,:out.shape[-1]]+out
                def get_axis(module,args,out):
                    captures["axis"]=F.normalize(out.float(),dim=-1)
                hooks=[model.path.register_forward_hook(get_surface),model.direction.register_forward_hook(get_axis)]
        try:
            act,info=self.inner.step_tokens(f[0],w[0],q,prev,lang,tick,force_start=force)
        finally:
            for handle in hooks:handle.remove()
        info["front_tokens"]=f[0].half().cpu().numpy()
        info["wrist_tokens"]=w[0].half().cpu().numpy()
        if captures:
            surface=captures["surface"][0,0].float()
            axis=captures["axis"][0,0]
            if model.mode=="turn":
                signal=F.normalize(surface[2]-surface[1],dim=-1,eps=1e-5)-F.normalize(surface[1]-surface[0],dim=-1,eps=1e-5)
            else:
                signal=F.normalize(surface[2],dim=-1,eps=1e-5)
            score=math.sqrt(len(axis))*(axis*signal).sum()+model.offset+.20*(info["pre_age"]-10)
            assert abs(float(score)-info["utility"])<2e-5
            info["geometry"]=(surface.half().cpu().numpy(),axis.half().cpu().numpy(),float(score))
        if force is not None:
            assert info["start"] is force
            if force:
                duration=10 if self.clock=="at10" else self.pattern[self.count%len(self.pattern)]
                self.count+=1;self.next=tick+duration
        return act,info


class VerifiedPolicy:
    """Qualify exact reached observations against the unwrapped released step."""
    def __init__(self,policy,model):
        self.policy=policy
        self.reference=PixelPolicy(model,"cuda")
        self.checked=0

    def step(self,front,wrist,q,prev,lang,tick):
        actual,info=self.policy.step(front,wrist,q,prev,lang,tick)
        expected,base=self.reference.step(front,wrist,q,prev,lang,tick)
        assert np.array_equal(actual,expected)
        for key in ("start","age","pre_age","utility","threshold"):
            assert info[key]==base[key],(tick,key,info[key],base[key])
        for key in ("state","proposal"):
            assert np.array_equal(info[key],base[key]),(tick,key)
        self.checked+=1
        return actual,info
