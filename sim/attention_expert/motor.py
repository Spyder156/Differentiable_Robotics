"""Install history-conditioned velocity projections in the released JAX sampler."""
import os
from multiprocessing.connection import Listener
from pathlib import Path
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from flow import load_policy,inputs,pack,NativeSampler
from cache import ROOT

def main():
    policy=load_policy();sampler=NativeSampler(policy._model)
    anchors={}
    with Listener(str(ROOT/"motor.sock"),family="AF_UNIX") as server:
        os.chmod(ROOT/"motor.sock",0o600)
        print("ready",flush=True)
        with server.accept() as con:
            while True:
                row=con.recv()
                if row is None:break
                mode=row["mode"]
                if mode=="stock":
                    w,b=sampler.weight,sampler.bias
                else:
                    if mode not in anchors:
                        with np.load(ROOT/"native_params"/(mode+".npz")) as z:
                            anchors[mode]=(jnp.asarray(z["left"]),jnp.pad(jnp.asarray(z["right"]),((0,0),(0,25))))
                    left,right=anchors[mode];alpha=row["alpha"]
                    w=(sampler.weight.astype(jnp.float32)+alpha*(left*jnp.asarray(row["gain"])[None,:])@right).astype(sampler.weight.dtype)
                    b=(sampler.bias.astype(jnp.float32)+alpha*jnp.asarray(row["shift"])@right).astype(sampler.bias.dtype)
                sampler.model.action_out_proj.kernel.value=w;sampler.model.action_out_proj.bias.value=b
                _,state=nnx.split(sampler.model)
                example=inputs(policy,row["img"],row["wrist"],row["q"],row["goal"])
                noise=np.random.default_rng(row["seed"]).standard_normal((10,32),dtype="f")
                flow=sampler.sample(state,jax.random.key(0),pack([example]),noise=jnp.asarray(noise[None]))
                result=policy._output_transform(dict(state=example["state"],actions=np.asarray(flow[0])))["actions"]
                if result.shape!=(10,7) or not np.isfinite(result).all():raise ValueError("Invalid released proposal")
                if row.get("check"):
                    from openpi_client import image_tools
                    img=lambda im:image_tools.convert_to_uint8(image_tools.resize_with_pad(im,224,224))
                    stock=policy.infer({"observation/image":img(row["img"]),"observation/wrist_image":img(row["wrist"]),"observation/state":row["q"],"prompt":row["goal"]},noise=noise)["actions"]
                    diff=float(np.max(np.abs(stock-result)))
                    print("stock parity",diff,flush=True)
                    if diff>1e-5:raise ValueError(f"Stock sampler drift {diff}")
                con.send(result)

if __name__=="__main__":main()
