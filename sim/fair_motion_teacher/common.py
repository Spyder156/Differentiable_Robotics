"""Untouched released action sampler and spatial camera observations for the timing readouts."""
import hashlib
from pathlib import Path
from types import MethodType

import jax.numpy as jnp
import numpy as np
from openpi.models import model as model_api
from openpi.shared.nnx_utils import module_jit
from flow import inputs,load_policy,pack

ROOT=Path("/workspace/fair_teacher")
HISTORY=5


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def array_sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def summary(self,obs):
    obs=model_api.preprocess_observation(None,obs,train=False)
    def cells(key):
        x,_=self.PaliGemma.img(obs.images[key],train=False)
        side=int(x.shape[1]**.5);assert side*side==x.shape[1] and side%4==0
        shape=(len(x),4,side//4,4,side//4,x.shape[-1])
        return x.astype(jnp.float32).reshape(shape).mean((2,4)).reshape(len(x),16,-1)
    text=self.PaliGemma.llm(obs.tokenized_prompt,method="embed")
    mask=obs.tokenized_prompt_mask[...,None]
    prompt=(text.astype(jnp.float32)*mask).sum(1)/jnp.maximum(mask.sum(1),1)
    return jnp.stack((cells("base_0_rgb"),cells("left_wrist_0_rgb")),1),prompt


class Motor:
    def __init__(self):
        self.policy=load_policy()
        self.read=module_jit(MethodType(summary,self.policy._model))

    def frame(self,obs,task):
        return inputs(self.policy,obs["img"],obs["wrist"],obs["state"],task)

    def features(self,rows):
        visual,text=self.read(pack(rows))
        return np.asarray(visual,dtype=np.float16),np.asarray(text,dtype=np.float16)

    def plan(self,obs,task,scene,t):
        key="fair-motion/"+scene+"/"+str(t)
        seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"little")
        # Identical to the existing fixed reference: physical tick controls the common noise.
        noise=np.random.default_rng(seed).standard_normal((10,32),dtype=np.float32)
        from openpi_client import image_tools
        image=lambda im:image_tools.convert_to_uint8(image_tools.resize_with_pad(im,224,224))
        inp={"observation/image":image(obs["img"]),"observation/wrist_image":image(obs["wrist"]),
             "observation/state":obs["state"],"prompt":task}
        value=np.asarray(self.policy.infer(inp,noise=noise)["actions"],dtype=np.float32)
        assert value.shape==(10,7) and np.isfinite(value).all()
        return value


def past_rows(history):
    rows=list(history)
    padded=[rows[0]]*(2*HISTORY-1-len(rows))+rows
    return padded[::2]


def write_array(path,**data):
    tmp=path.with_suffix(".part")
    with tmp.open("wb") as out:np.savez_compressed(out,**data)
    tmp.replace(path)

