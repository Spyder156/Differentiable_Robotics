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
from flow import NativeSampler, inputs, load_policy, pack
from vision import summary

MODES=("stock","fixed","direct","turn")
LIMITS={"spatial":220,"object":280,"goal":300,"10":520}


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def registered():
    # First two complete task-balanced waves use IDs 0 and 4 in each suite.
    return [(suite,idx) for idx in (0,4,1,2,3,5,6,7,8,9) for suite in LIMITS]


def mixed_scores(models,motor,clock,observed,age):
    m=models["fixed" if motor=="stock" else motor]
    with torch.inference_mode():
        latest=list(observed)
        padded=[latest[0]]*(3-len(latest))+latest
        v,q=map(np.stack,zip(*padded))
        z=m.mix(torch.from_numpy(v[None]).float(),torch.from_numpy(q[None]).float())
        clock_path=z if clock not in models or models[clock] is m else models[clock].mix(torch.from_numpy(v[None]).float(),torch.from_numpy(q[None]).float())
        score=float(models[clock].logit(clock_path,age,clock)) if clock in ("direct","turn") else 0
        b=m.condition(z[:,-1])[0].numpy()
    return score,b


def main(root, extension=False, paired_clock=False):
    global MODES
    root=Path(root)
    out=root/"trials";out.mkdir(exist_ok=True)
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    models={k:load(root,k) for k in ("fixed","direct","turn")}
    mats={}
    for mode in MODES:
        m=models["fixed" if mode=="stock" else mode]
        left=m.left.detach().numpy()
        right=np.pad(m.right.detach().numpy(),((0,0),(0,25)))
        if mode=="stock":right=np.zeros_like(right)
        mats[mode]=(left,right)
    policy=load_policy()
    vision=module_jit(MethodType(summary,policy._model))
    sample=NativeSampler(policy._model)
    exe="/opt/aktok_recovery_sim/venv/bin/python"
    conns=[];children=[];handles=[]
    main_arms={m:(m,m if m in ("direct","turn") else "fixed") for m in ("stock","fixed","direct","turn")}
    cross_arms={"turn_at8":("turn","fixed"),"direct_at8":("direct","fixed"),
                "stock_turn":("stock","turn"),"stock_direct":("stock","direct")}
    lookup_arms={kind+"_"+rule:(kind,rule) for kind in ("direct","turn") for rule in ("instruction","global")}
    schedules=json.loads((root/"training_schedules.json").read_text()) if extension else {}
    paired_arms={"stock":("stock","fixed"),"stock_turn":("stock","turn"),
                 "turn_at8":("turn","fixed"),"turn":("turn","turn")}
    if paired_clock:
        order=[("same_process",("10",4))]
    elif extension:
        order=[("crossover",case) for case in registered()[:8]]+[("friction",case) for case in registered()[:8]]
        order += [("lookup",case) for case in registered()[:8]]+[("crossover",case) for case in registered()[8:]]
    else:
        order=[("trials",case) for case in registered()]
    roster=[dict(panel=p,suite=s,task=i,init=12) for p,(s,i) in order]
    plan=dict(cases=roster,modes=MODES,block=16,opportunities=[6,8,10],default=8,env_seed=7,
              weights={k:digest(np.fromfile(root/(k+".pt"),dtype="u1")) for k in models},
              implementation=digest(np.fromfile(__file__,dtype="u1")),policy="pi05_libero")
    if extension:plan["source_schedules"]=schedules
    lock=root/("paired_clock.json" if paired_clock else "extension.json" if extension else "deployment.json")
    if lock.exists():assert json.loads(lock.read_text())==json.loads(json.dumps(plan))
    else:lock.write_text(json.dumps(plan,indent=2)+"\n")
    env=dict(os.environ,MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    try:
        for i in range(4):
            socket=str(root/f"env_{os.getpid()}_{i}.sock")
            log=(root/f"env_{i}.log").open("a");handles.append(log)
            proc=subprocess.Popen([exe,"-u",str(Path(__file__).with_name("environment.py")),socket],env=env,stdout=log,stderr=log)
            children.append(proc)
            for _ in range(600):
                if Path(socket).exists():break
                if proc.poll() is not None:raise RuntimeError("Simulator failed to start. See env log")
                time.sleep(.1)
            conns.append(Client(socket,family="AF_UNIX"))
        for panel,(suite,idx) in order:
            mapping=paired_arms if panel=="same_process" else cross_arms if panel=="crossover" else lookup_arms if panel=="lookup" else main_arms
            MODES=tuple(mapping)
            out=root/panel;out.mkdir(exist_ok=True)
            case=f"{suite}_{idx:02}_12"
            if all((out/f"{case}_{m}.npz").exists() for m in MODES):continue
            for c in conns:c.send(dict(suite=suite,index=idx,layout=12,friction=.25 if panel=="friction" else 1.0))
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
                                                mode=m,suite=suite,task=idx,instruction=o["task"],layout=12,initial=signatures[0],panel=panel,friction=o.get("friction",1.),modified_geoms=o.get("modified_geoms",0))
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
                        motor,clock=mapping[m]
                        score,contexts[m]=mixed_scores(models,motor,clock,histories[m],age)
                        if age:
                            boundary=(age==8) if clock=="fixed" else (age==10 or score>0)
                            if clock in ("instruction","global"):
                                source=schedules[motor]
                                instruction=obs[m]["task"].lower().replace("_"," ").strip()
                                choice=source["instructions"].get(instruction,source["global_age"]) if clock=="instruction" else source["global_age"]
                                boundary=age==choice
                            if boundary:second[m]=True
                        trace[m]["scores"].append([tick,score,float(boundary)])
                    if boundary:calls.append(m)
                if calls:
                    seed=int(hashlib.sha256(f"pi-time/{case}/{tick}".encode()).hexdigest()[:8],16)
                    noise=jnp.asarray(np.random.default_rng(seed).standard_normal((1,10,32),dtype="f"))
                    for m in calls:
                        batch=pack([transformed[m]])
                        motor,clock=mapping[m]
                        left,right=mats[motor]
                        pred=np.asarray(sample(motor,batch,noise,left,right,contexts[m]))
                        if m=="stock" and not (root/"native_parity.json").exists():
                            reference=np.asarray(policy._sample_actions(jax.random.key(0),batch,noise=noise))
                            error=float(np.abs(reference-pred).max())
                            assert error<1e-4,error
                            (root/"native_parity.json").write_text(json.dumps(dict(max_error_same_batch=error,
                                  same_projection=True,method="Released sampler with exact projection weights and bias")))
                        actions=policy._output_transform({"state":transformed[m]["state"],"actions":pred[0]})["actions"]
                        assert actions.shape==(10,7) and np.isfinite(actions).all()
                        active_plan[m]=actions;last_launch[m]=tick
                        trace[m]["launch"].append(tick);trace[m]["plans"].append(actions.copy())
                for m in modes:
                    a=active_plan[m][tick-last_launch[m]];trace[m]["a"].append(a.copy())
                    conns[MODES.index(m)].send(dict(action=a.tolist()))
                for m in modes:obs[m]=conns[MODES.index(m)].recv()
            print(panel,case,{m:int(obs[m]["done"]) for m in MODES},flush=True)
    finally:
        for c in conns:
            try:c.send(None);c.close()
            except (BrokenPipeError,EOFError):pass
        for proc in children:
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.terminate()
        for log in handles:log.close()


if __name__=="__main__":main(sys.argv[1],"--extension" in sys.argv[2:],"--paired-clock" in sys.argv[2:])
