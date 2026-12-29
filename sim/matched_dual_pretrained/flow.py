"""Extract the released action expert's native velocity features and deploy a learned projection."""
import argparse
import json
import os
from pathlib import Path
from types import MethodType

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as model_api
from openpi.models.pi0 import make_attn_mask
from openpi.policies import policy_config
from openpi.shared.nnx_utils import module_jit
from openpi.training import config
from openpi_client import image_tools

ASSETS = Path("/opt/aktok_openpi_recovery/assets")
os.environ.setdefault("OPENPI_DATA_HOME", str(ASSETS/"openpi-cache"))


def load_policy():
    return policy_config.create_trained_policy(config.get_config("pi05_libero"), ASSETS/"pi05_libero")


def inputs(policy, front, wrist, state, task, actions=None):
    def image(frame):
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(frame, 224, 224))
    args = {"observation/image":image(front), "observation/wrist_image":image(wrist),
            "observation/state":np.asarray(state, dtype="f"), "prompt":task}
    if actions is not None:
        args["actions"] = np.asarray(actions, dtype="f").copy()
    return policy._input_transform(args)


def pack(rows):
    arrays=jax.tree.map(lambda *v:jnp.asarray(np.stack(v)),*rows)
    return model_api.Observation.from_dict(arrays)


def feature(self, obs, x, time):
    obs=model_api.preprocess_observation(None, obs, train=False)
    p,pm,pa=self.embed_prefix(obs)
    s,sm,sa,cond=self.embed_suffix(obs,x,time)
    mask=jnp.concatenate([pm,sm],axis=1)
    (unused, hidden),_=self.PaliGemma.llm([p,s], mask=make_attn_mask(mask,jnp.concatenate([pa,sa])),
                            positions=jnp.cumsum(mask,axis=1)-1, adarms_cond=[None,cond])
    hidden=hidden[:,-self.action_horizon:]
    return hidden.astype(jnp.float32),self.action_out_proj(hidden).astype(jnp.float32)


def conditioned(self, obs, noise, left, right, bias):
    # Factor the released sampler into its unchanged prefix cache and ten native flow steps.
    obs=model_api.preprocess_observation(None,obs,train=False)
    p,pm,pa=self.embed_prefix(obs)
    _,cache=self.PaliGemma.llm([p,None],mask=make_attn_mask(pm,pa),positions=jnp.cumsum(pm,axis=1)-1)
    def step(carry):
        x,time=carry
        s,sm,sa,cond=self.embed_suffix(obs,x,jnp.broadcast_to(time,(x.shape[0],)))
        pre=jnp.broadcast_to(pm[:,None,:],(s.shape[0],s.shape[1],p.shape[1]))
        mask=jnp.concatenate([pre,make_attn_mask(sm,sa)],axis=-1)
        pos=pm.sum(axis=1)[:,None]+jnp.cumsum(sm,axis=1)-1
        (_,hidden),_=self.PaliGemma.llm([None,s],mask=mask,positions=pos,kv_cache=cache,adarms_cond=[None,cond])
        hidden=hidden[:,-self.action_horizon:]
        native=self.action_out_proj(hidden)
        extra=(hidden.astype(jnp.float32) @ left + bias[:,None,:]) @ right
        return x - .1*(native+extra),time-.1
    pred,_=jax.lax.while_loop(lambda state:state[1]>=.05, step,(noise,1.))
    return pred


def extract(folder):
    plan=json.loads((folder/"protocol.json").read_text())
    tasks=json.loads((folder/"tasks.json").read_text())
    pixels=dict(np.load(folder/"pixels.npz"))
    policy=load_policy()
    encode=module_jit(MethodType(feature,policy._model))
    rng=np.random.default_rng(83711)
    cached={k:[] for k in ("hidden","native","target")}
    for i,row in enumerate(plan["rows"]):
        times=plan["ages"]
        correlated_noise=rng.standard_normal((20,32),dtype=np.float32)
        t=float(rng.beta(1.5,1)*.999+.001)
        batch=[inputs(policy,pixels["front"][i,j],pixels["wrist"][i,j],pixels["q"][i,j],
                      tasks[str(row["task"])],pixels["a"][i,j]) for j in range(len(times))]
        actions=np.stack([item.pop("actions") for item in batch])
        assert actions.shape == (4,10,32)
        noise=np.stack([correlated_noise[age:age+10] for age in times])
        hidden,native=encode(pack(batch),jnp.asarray(noise*t+actions*(1-t)),jnp.full(4,t))
        cached["hidden"].append(np.asarray(hidden,dtype="f2"))
        cached["native"].append(np.asarray(native))
        cached["target"].append(noise-actions)
        if i%20==0: print("cached",i+1,"of",len(plan["rows"]),flush=True)
    np.savez(folder/"flow_features.npz",**{k:np.stack(v) for k,v in cached.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    extract(parser.parse_args().folder)
