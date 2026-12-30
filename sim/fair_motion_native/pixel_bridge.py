"""Fresh task policy on arrived RGB. Only donor durations may cross episodes."""
import json
from pathlib import Path

import numpy as np
import torch
from pixel_actor import MAX_AGE, MIN_AGE, PixelPolicy


class Language:
    def __init__(self, inputs):
        with np.load(inputs/"text_clip.npz") as f:
            pooled=(f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None]
        self.language=torch.as_tensor(pooled,device="cuda",dtype=torch.float32)
        self.ids={self.clean(v):int(k) for k,v in json.loads((inputs/"tasks.json").read_text()).items()}

    @staticmethod
    def clean(s):
        return " ".join(s.replace("_"," ").lower().split())


def pixel_assets(root,model_path):
    actor=PixelPolicy.load(model_path,"cuda").model
    return actor,Language(root/"inputs")


class FreePolicy:
    def __init__(self, model, clock, donor):
        self.inner=PixelPolicy(model,"cuda")
        self.clock=clock
        self.pattern=donor["durations"] if donor else []
        if clock=="rotated":
            k=max(1,len(self.pattern)//2)%len(self.pattern)
            self.pattern=self.pattern[k:]+self.pattern[:k]
        assert all(MIN_AGE<=d<=MAX_AGE for d in self.pattern)
        self.count=0
        self.next=0

    def step(self,front,wrist,q,prev,lang,tick):
        force=None if self.clock=="live" else tick==self.next
        act,info=self.inner.step(front,wrist,q,prev,lang,tick,force_start=force)
        if force is not None:
            assert info["start"] is force
            if force:
                duration=10 if self.clock=="at10" else self.pattern[self.count%len(self.pattern)]
                self.count+=1;self.next=tick+duration
        return act,info
