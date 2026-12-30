"""Verify actual loss gradients in each upstream region, independent of optimizer weight decay."""
import json
from pathlib import Path
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from bank import Bank,ROOT
from mini import H,MODES,factory
from train import loss,unpack


def group(path):
    if path.startswith("pi/PaliGemma/img/"):return "siglip"
    if path.startswith("pi/PaliGemma/llm/"):
        return "gemma_action_expert" if any(part.endswith("_1") for part in path.split("/")) else "gemma_prefix"
    if path.startswith("pi/time_mlp"):return "flow_time"
    if path.startswith("pi/action_"):return "flow_action_projection"
    if path.split("/")[0] in ("queue","orientation","bend"):return "boundary"
    return "temporal_and_sensor_mixer"


def flatten(x,trail=()):
    if isinstance(x,dict):
        for k,v in x.items():yield from flatten(v,trail+(str(k),))
    else:yield "/".join(trail),x


def main():
    bank=Bank();batch=jax.tree.map(jnp.asarray,bank.batch(np.random.default_rng(72119),8))
    out={}
    for mode in MODES:
        file=ROOT/"runs"/f"{mode}_11"/"step2400.msgpack"
        while not file.exists():time.sleep(5)
        m=factory(11,mode);graph,template,rest=nnx.split(m,nnx.Param,...)
        params=unpack(file.read_bytes(),template)
        def objective(p):
            return loss(nnx.merge(graph,p,rest),batch,jnp.zeros(H),True)[0]
        grads=jax.jit(jax.grad(objective))(params)
        sums={};names={}
        for name,a in flatten(grads.to_pure_dict()):
            k=group(name);sums[k]=sums.get(k,0.)+float(jnp.sum(jnp.square(a.astype(jnp.float32))))
            names.setdefault(k,[]).append(name)
        out[mode]=dict(l2={k:v**.5 for k,v in sums.items()},example_parameters={k:n[:3] for k,n in names.items()})
        print(mode,out[mode]["l2"],flush=True)
    (ROOT/"gradients.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":main()

