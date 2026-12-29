"""Run matched, closed-loop LIBERO episodes with native π flow sampling and causal timing."""
import hashlib
import json
import os
from collections import deque
from multiprocessing.connection import Client
from pathlib import Path
import subprocess
import sys
import time
from types import MethodType

import jax
import jax.numpy as jnp
import numpy as np
import torch
from openpi.shared.nnx_utils import module_jit
from adapter import load
from flow import conditioned, inputs, load_policy, pack
from vision import summary

MODES=("stock","fixed","direct","turn")
LIMITS={"spatial":220,"object":280,"goal":300,"10":520}


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def registered():
    # First two complete task-balanced waves use IDs 0 and 4 in each suite.
    return [(suite,idx) for idx in (0,4,1,2,3,5,6,7,8,9) for suite in LIMITS]


def mixed_scores(models,mode,observed,age):
    m=models["fixed" if mode=="stock" else mode]
    with torch.inference_mode():
        latest=list(observed)
        padded=[latest[0]]*(3-len(latest))+latest
        v,q=map(np.stack,zip(*padded))
        z=m.mix(torch.from_numpy(v[None]).float(),torch.from_numpy(q[None]).float())
        score=float(m.logit(z,age,mode)) if mode in ("direct","turn") else 0
        b=m.condition(z[:,-1])[0].numpy()
    return score,b


def main(root):
    root=Path(root)
    out=root/"trials";out.mkdir(exist_ok=True)
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    models={k:load(root,k) for k in MODES if k!="stock"}
    mats={}
    for mode in MODES:
        m=models["fixed" if mode=="stock" else mode]
        left=m.left.detach().numpy()
        right=np.pad(m.right.detach().numpy(),((0,0),(0,25)))
        if mode=="stock":right=np.zeros_like(right)
        mats[mode]=(left,right)
    policy=load_policy()
    vision=module_jit(MethodType(summary,policy._model))
    sample=module_jit(MethodType(conditioned,policy._model))
    exe="/opt/aktok_recovery_sim/venv/bin/python"
    conns=[];children=[];handles=[]
    roster=[dict(suite=s,task=i,init=12) for s,i in registered()]
    plan=dict(cases=roster,modes=MODES,block=16,opportunities=[6,8,10],default=8,env_seed=7,
              weights={k:digest(np.fromfile(root/(k+".pt"),dtype="u1")) for k in models},
              implementation=digest(np.fromfile(__file__,dtype="u1")),policy="pi05_libero")
    lock=root/"deployment.json"
    if lock.exists():assert json.loads(lock.read_text())==json.loads(json.dumps(plan))
    else:lock.write_text(json.dumps(plan,indent=2)+"\n")
    env=dict(os.environ,MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    try:
        for i in range(4):
            socket=str(root/f"env_{os.getpid()}_{i}.sock")
            log=(root/f"env_{i}.log").open("a");handles.append(log)
            proc=subprocess.Popen([exe,"-u",str(root/"environment.py"),socket],env=env,stdout=log,stderr=log)
            children.append(proc)
            for _ in range(600):
                if Path(socket).exists():break
                if proc.poll() is not None:raise RuntimeError("Simulator failed to start. See env log")
                time.sleep(.1)
            conns.append(Client(socket,family="AF_UNIX"))
        for suite,idx in registered():
            case=f"{suite}_{idx:02}_12"
            if all((out/f"{case}_{m}.npz").exists() for m in MODES):continue
            for c in conns:c.send(dict(suite=suite,index=idx,layout=12))
            obs={m:c.recv() for m,c in zip(MODES,conns)}
            signatures=[(o["physics"],digest(o["q"]),digest(o["front"]),digest(o["wrist"])) for o in obs.values()]
            assert len(set(signatures))==1,(case,"initial state",signatures)
            histories={m:deque(maxlen=3) for m in MODES}
            alive=set(MODES);active_plan={};last_launch={};second={};contexts={}
            trace={m:{k:[] for k in ("a","q","launch","plans","frames","front","wrist","physics","camera_hash","wrist_hash","scores")} for m in MODES}
            for tick in range(LIMITS[suite]+1):
                for m in list(alive):
                    o=obs[m];tr=trace[m]
                    tr["q"].append(o["q"]);tr["physics"].append(o["physics"])
                    tr["camera_hash"].append(digest(o["front"]));tr["wrist_hash"].append(digest(o["wrist"]))
                    done=o["done"] or tick==LIMITS[suite]
                    if tick%8==0 or done:
                        tr["frames"].append(tick);tr["front"].append(o["front"][::4,::4].copy());tr["wrist"].append(o["wrist"][::4,::4].copy())
                    if done:
                        name=out/f"{case}_{m}.npz"
                        with name.with_suffix(".part").open("wb") as stream:
                            np.savez_compressed(stream,**{k:np.asarray(v) for k,v in tr.items()},success=o["done"],steps=tick,
                                                mode=m,suite=suite,task=idx,instruction=o["task"],layout=12,initial=signatures[0])
                        name.with_suffix(".part").replace(name);alive.remove(m)
                if not alive:break
                modes=[m for m in MODES if m in alive]
                age=tick%16
                if tick%2==0:
                    transformed={m:inputs(policy,obs[m]["front"],obs[m]["wrist"],obs[m]["q"],obs[m]["task"]) for m in modes}
                    padded=modes+[modes[0]]*(4-len(modes))
                    sensor=np.asarray(vision(pack([transformed[m] for m in padded])))
                    for i,m in enumerate(modes):histories[m].append((sensor[i].astype("f2").astype("f"),obs[m]["q"]))
                calls=[]
                for m in modes:
                    if age==0:second[m]=False
                    boundary=age==0
                    if age in (0,6,8,10) and (age==0 or not second[m]):
                        score,contexts[m]=mixed_scores(models,m,histories[m],age)
                        if age:
                            boundary=(age==8) if m in ("stock","fixed") else (age==10 or score>0)
                            if boundary:second[m]=True
                        trace[m]["scores"].append([tick,score,float(boundary)])
                    if boundary:calls.append(m)
                if calls:
                    padded=calls+[calls[0]]*(4-len(calls))
                    batch=pack([transformed[m] for m in padded])
                    seed=int(hashlib.sha256(f"pi-time/{case}/{tick}".encode()).hexdigest()[:8],16)
                    noise=np.random.default_rng(seed).standard_normal((10,32),dtype="f")
                    noise=jnp.asarray(np.broadcast_to(noise,(4,10,32)).copy())
                    left,right=map(np.stack,zip(*(mats[m] for m in padded)))
                    pred=np.asarray(sample(batch,noise,jnp.asarray(left),jnp.asarray(right),jnp.asarray(np.stack([contexts[m] for m in padded]))))
                    if not (root/"native_parity.json").exists():
                        from openpi.models import model as api
                        first=pack([transformed["stock"]])
                        official=np.asarray(policy._sample_actions(jax.random.key(0),first,noise=noise[:1]))[0]
                        difference=float(np.abs(official-pred[0]).max())
                        # Also test identical batch shape to separate batch-kernel rounding.
                        reference=np.asarray(policy._sample_actions(jax.random.key(0),batch,noise=noise))[0]
                        matched=float(np.abs(reference-pred[0]).max())
                        assert matched<1e-4,(difference,matched)
                        (root/"native_parity.json").write_text(json.dumps(dict(max_error_same_batch=matched,max_error_singleton=difference)))
                    for i,m in enumerate(calls):
                        actions=policy._output_transform({"state":transformed[m]["state"],"actions":pred[i]})["actions"]
                        assert actions.shape==(10,7) and np.isfinite(actions).all()
                        active_plan[m]=actions;last_launch[m]=tick
                        trace[m]["launch"].append(tick);trace[m]["plans"].append(actions.copy())
                for m in modes:
                    a=active_plan[m][tick-last_launch[m]];trace[m]["a"].append(a.copy())
                    conns[MODES.index(m)].send(dict(action=a.tolist()))
                for m in modes:obs[m]=conns[MODES.index(m)].recv()
            print(case,{m:int(obs[m]["done"]) for m in MODES},flush=True)
    finally:
        for c in conns:
            try:c.send(None);c.close()
            except (BrokenPipeError,EOFError):pass
        for proc in children:
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.terminate()
        for log in handles:log.close()


if __name__=="__main__":main(sys.argv[1])
