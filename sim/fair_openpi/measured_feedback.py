"""Replace the motor's issued-command history with observed 6-DoF motion and aperture change."""
import hashlib
import json
from pathlib import Path
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.spatial.transform import Rotation

from bank import ROOT as PARENT, Bank
from mini import factory
from train import B, calibrate, functions, pack, unpack


OUT = Path("/workspace/fair_motion_feedback")
ARMS = (("stock","stock"), ("stock_matched","stock_matched"),
        ("command_fixed","mixed_fixed"), ("motion_fixed","mixed_fixed"),
        ("command_direct","direct"), ("motion_direct","direct"),
        ("command_turn","turn"), ("motion_turn","turn"))


def increment(current, previous):
    current=np.atleast_2d(current)
    previous=np.atleast_2d(previous)
    translation=current[:,:3]-previous[:,:3]
    rotation=(Rotation.from_rotvec(current[:,3:6])*Rotation.from_rotvec(previous[:,3:6]).inv()).as_rotvec()
    aperture=abs(current[:,6]-current[:,7])-abs(previous[:,6]-previous[:,7])
    return np.column_stack((translation,rotation,aperture)).astype(np.float32)


def normalize(x, stats):
    offset,scale=np.asarray(stats,dtype=np.float32)
    return ((x-offset)/scale*2-1).clip(-4,4)


def physical_history(bank):
    values=np.empty_like(bank.prev)
    for lo,hi,_,episode,_,_ in bank.roster:
        with np.load(PARENT/"data"/f"ep{episode}.npz") as z:
            q=z["q"]
            values[lo]=0
            values[lo+1:hi]=increment(q[1:],q[:-1])
    lo,hi=np.quantile(values[bank.splits["train"]],[.01,.99],axis=0).astype(np.float32)
    stats=[lo.tolist(),np.maximum(hi-lo,1.e-5).tolist()]
    (OUT/"motion_normalization.json").write_text(json.dumps(stats)+"\n")
    return normalize(values,stats)


def fit(bank,arm,mode,seed):
    folder=OUT/"runs"/f"{arm}_{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/"step43200.json"
    if receipt.exists():
        return
    parent=PARENT/"runs"/f"{mode}_{seed}"/"step38400.msgpack"
    raw=parent.read_bytes()
    expected=json.loads(parent.with_suffix(".json").read_text())["sha256"]
    assert hashlib.sha256(raw).hexdigest()==expected
    graph,params,rest=nnx.split(factory(seed,mode),nnx.Param,...)
    params=unpack(raw,params)
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(2.e-4,weight_decay=.01))
    update,infer,decision=functions(graph,rest,tx)
    state=tx.init(params)
    center=jnp.zeros(10)
    gen=np.random.default_rng(850163+seed)
    fingerprint=bytes(32)
    begin=time.monotonic()
    for step in range(1,4801):
        batch=bank.batch(gen,B)
        fingerprint=hashlib.sha256(fingerprint+batch[1][:,0,:7].tobytes()+batch[-1].tobytes()).digest()
        params,state,center,loss=update(params,state,center,batch,True)
        if step==1 or step%600==0:
            values=np.asarray(loss).tolist()
            assert np.isfinite(values).all()
            print(arm,seed,step,values,flush=True)
    source=calibrate(params,bank,infer,decision,mode)
    raw=pack(params)
    target=receipt.with_suffix(".msgpack")
    part=target.with_suffix(".part")
    part.write_bytes(raw);part.replace(target)
    record=dict(arm=arm,mode=mode,seed=seed,steps=43200,extra=4800,batch=B,parent=expected,draw=fingerprint.hex(),
                input="measured" if arm.startswith("motion_") else "issued",sha256=hashlib.sha256(raw).hexdigest(),
                source=source,seconds=time.monotonic()-begin)
    part.write_text(json.dumps(record,indent=2)+"\n");part.replace(receipt)


def main():
    bank=Bank()
    original=bank.prev
    motion=physical_history(bank)
    for seed in (11,22,33):
        for arm,mode in ARMS:
            bank.prev=motion if arm.startswith("motion_") else original
            fit(bank,arm,mode,seed)
    (OUT/"fit.complete").touch()


if __name__=="__main__":
    main()

