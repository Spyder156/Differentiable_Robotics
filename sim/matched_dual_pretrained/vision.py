"""Read temporally ordered camera and instruction representations from the public π checkpoint."""
import json
from pathlib import Path
import sys
from types import MethodType

import jax.numpy as jnp
import numpy as np
from openpi.models import model as model_api
from openpi.shared.nnx_utils import module_jit
from flow import inputs, load_policy, pack


def summary(self, obs):
    obs=model_api.preprocess_observation(None,obs,train=False)
    # Use the released vision tower for each live camera; ignore its padding camera.
    front,_=self.PaliGemma.img(obs.images["base_0_rgb"],train=False)
    wrist,_=self.PaliGemma.img(obs.images["left_wrist_0_rgb"],train=False)
    language=self.PaliGemma.llm(obs.tokenized_prompt,method="embed")
    mask=obs.tokenized_prompt_mask[...,None]
    text=(language.astype(jnp.float32)*mask).sum(1)/jnp.maximum(1,mask.sum(1))
    return jnp.stack([front.astype(jnp.float32).mean(1),wrist.astype(jnp.float32).mean(1),text],axis=1)


def extract(folder):
    spec=json.loads((folder/"protocol.json").read_text())
    tasks=json.loads((folder/"tasks.json").read_text())
    data=dict(np.load(folder/"history.npz"))
    pi=load_policy()
    encode=module_jit(MethodType(summary,pi._model))
    out=[]
    for i,r in enumerate(spec["rows"]):
        block=[]
        for start in (0,4):
            batch=[inputs(pi,data["front"][i,j],data["wrist"][i,j],data["q"][i,j],tasks[str(r["task"])])
                   for j in range(start,start+4)]
            block.extend(np.asarray(encode(pack(batch)),dtype="f2"))
        out.append(np.stack(block))
        if i%30==0:print("camera blocks",i+1,flush=True)
    np.savez(folder/"vision_features.npz",features=np.stack(out),states=data["q"])


if __name__=="__main__":extract(Path(sys.argv[1]))
