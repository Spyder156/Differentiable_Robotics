"""Check the stock prefix and the native cached sampler against our scaled execution path."""
import json
from pathlib import Path
from unittest.mock import patch

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as model_api
from mini import D,H,P,T,factory


def main():
    m=factory(11,"stock");b=1
    gen=np.random.default_rng(29);rgb=jnp.array(gen.integers(0,256,(b,T,2,64,64,3),dtype=np.uint8))
    ids=jnp.array(gen.integers(0,400,(b,T,P),dtype=np.int32));valid=jnp.arange(P)[None,None,:]<jnp.full((b,T,1),48)
    q=jnp.zeros((b,T,8));prev=jnp.zeros((b,T,7))
    spatial=m.spatial(rgb);px,mask,h=m.encode(spatial,q,prev,ids,valid)
    images={key:rgb[:,-1,i].astype(jnp.float32)/127.5-1 for i,key in enumerate(("base_0_rgb","left_wrist_0_rgb"))}
    obs=model_api.Observation(images=images,image_masks={k:jnp.ones((b,),bool) for k in images},
                              state=jnp.zeros((b,32)),tokenized_prompt=ids[:,-1],tokenized_prompt_mask=valid[:,-1])
    original,keep,_=m.pi.embed_prefix(obs)
    noise=jax.random.normal(jax.random.key(72),(b,H,32))
    # Observation is already resized, normalized and supplied with both active views.
    with patch.object(model_api,"preprocess_observation",lambda key,x,**kwargs:x):
        base=m.pi.sample_actions(jax.random.key(2),obs,noise=noise,num_steps=4)
    measured=m.sample(px,mask,noise,4)
    err=np.array(abs(measured-base));prefix=float(jnp.max(jnp.abs(px-original)))
    params=jax.tree_util.tree_leaves(nnx.state(m,nnx.Param))
    rec=dict(prefix_max_abs=prefix,mask_equal=bool(jnp.array_equal(mask,keep)),sampler_max_abs=float(err.max()),
             sampler_mean_abs=float(err.mean()),modules=len(params),parameters=sum(v.size for v in params),
             shapes=dict(spatial=list(spatial.shape),history=list(h.shape),action=list(measured.shape)),
             openpi_revision="215abfb217dbac7d5f1273282331b9b1866c0479",
             note="Upstream cached Euler vs joint no-cache Euler, four steps with common noise, bfloat16 transformer.")
    print(rec,flush=True)
    assert rec["mask_equal"] and prefix<.06 and err.mean()<.06 and err.max()<.3
    Path("parity.json").write_text(json.dumps(rec,indent=2)+"\n")

if __name__=="__main__":main()

