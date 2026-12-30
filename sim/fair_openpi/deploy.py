"""Batch sensing across independent physics engines and pay only for requested motor calls."""
from collections import deque
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from bank import ROOT,Encoded
from mini import D,H,T,MODES,factory
from train import unpack
from sim_client import Sim


def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def random_field(case,t):
    label=f"openpi-mini/37/{case['suite']}/{case['task']}/{case['init']}/{t}"
    seed=int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],"little")
    return np.random.default_rng(seed).standard_normal((H,32),dtype=np.float32)


def pixels(obs):
    return np.stack([np.asarray(Image.fromarray(obs[k]).resize((64,64),Image.Resampling.BICUBIC)) for k in ("img","wrist")])


class Policy:
    def __init__(self,mode,seed):
        model=factory(seed,mode)
        self.mode=mode
        self.graph,self.template,self.rest=nnx.split(model,nnx.Param,...)
        self.vision=jax.jit(lambda p,x:nnx.merge(self.graph,p,self.rest).spatial(x))
        def mix(p,vision,q,prev,ids,mask,plan,age):
            m=nnx.merge(self.graph,p,self.rest);prefix,valid,h=m.encode(vision,q,prev,ids,mask)
            return prefix,valid,h[:,-1],m.score(h,plan,age)
        self.mix=jax.jit(mix)
        self.motor=jax.jit(lambda p,pref,mask,eps:nnx.merge(self.graph,p,self.rest).sample(pref,mask,eps,4))

    def load(self,path):
        self.params=unpack(path.read_bytes(),self.template)
        self.receipt=json.loads(path.with_suffix(".json").read_text())
        assert self.receipt["sha256"]==hashlib.sha256(path.read_bytes()).hexdigest()


def run_batch(policy,encoder,envs,executor,cases,out,rule,measured=None,variant=None):
    filenames = [f"{c['id']}_{variant or policy.mode}_{rule}.npz" for c in cases]
    with ExitStack() as resources:
        captures = [None] * len(cases)
        if os.environ.get("OPENPI_CAMERA_TAKES"):
            from camera_capture import selected_captures
            captures = selected_captures(out.name, filenames, resources)
        _run_batch(policy, encoder, envs, executor, cases, out, rule, measured, variant, filenames, captures)


def _run_batch(policy,encoder,envs,executor,cases,out,rule,measured,variant,filenames,captures):
    def reset(args):
        env,c=args;obs=env.fresh_reset(c["suite"],c["task"],c["init"])
        initial=[env.fingerprint(),*(sha(obs[k]) for k in ("img","wrist","state"))]
        if c["dy"]:env._send(dict(cmd="set_shift",dy=c["dy"]));assert env._recv()
        return obs,initial
    pairs=list(executor.map(reset,zip(envs,cases)));n=len(cases)
    obs=[u[0] for u in pairs];first=[u[1] for u in pairs]
    tasks=[o["task"] for o in obs];horizons=[o["max_steps"] for o in obs]
    tags=[("start","plans","a","q","signatures","frames","front","wrist","latent","scores") for _ in cases]
    records=[{key:[] for key in keys} for keys in tags]
    histories=[deque(maxlen=2*T-1) for _ in cases];alive=np.ones(n,bool)
    previous_pose=[None]*n
    prev=np.zeros((n,7),"f");held=np.zeros((n,H,32),"f");issued=np.zeros((n,H,7),"f")
    origin=np.zeros(n,np.int32);tapes=[];links=[]
    for c in cases:
        if rule=="donor":
            path=out/f"{c['donor']}_{policy.mode}_live.npz"
            with np.load(path) as z:tape=np.diff(z["start"]).astype(int).tolist()
            assert len(tape)>0
            tapes.append(tape);links.append(hashlib.sha256(path.read_bytes()).hexdigest())
        else:tapes.append([]);links.append("")
    for t in range(max(horizons)+1):
        for i in np.flatnonzero(alive):
            r=records[i];o=obs[i]
            if captures[i] is not None:
                captures[i].append(o)
            r["q"].append(o["state"]);r["signatures"].append([sha(o[k]) for k in ("img","wrist","state")])
            done=bool(o.get("done")) or t==horizons[i]
            if t%6==0 or done:
                r["frames"].append(t);r["front"].append(o["img"][::4,::4].copy());r["wrist"].append(o["wrist"][::4,::4].copy())
            if done:alive[i]=False
        if not alive.any():break
        active=np.flatnonzero(alive)
        # A completed lane never enters either the sensor encoder or the motor again.
        eye=np.asarray(policy.vision(policy.params,np.stack([pixels(obs[i]) for i in active])))
        args=[]
        for j,i in enumerate(active):
            q=encoder.scaled(obs[i]["state"],"q");p=encoder.scaled(prev[i],"a")
            if measured is not None:
                current=obs[i]["state"]
                prior=current if previous_pose[i] is None else previous_pose[i]
                p=measured(current,prior)
                previous_pose[i]=current.copy()
            ids,mask=encoder.prompt(tasks[i],q)
            item=(eye[j],q,p,ids,mask);hist=histories[i];hist.append(item)
            rows=([hist[0]]*(2*T-1-len(hist))+list(hist))[::2]
            args.append([np.stack(v) for v in zip(*rows)])
        batch=[np.stack(v) for v in zip(*args)]
        ages=t-origin[active]
        prefix,mask,latent,score=policy.mix(policy.params,*batch,held[active],ages)
        score=np.asarray(score);latent=np.asarray(latent)
        calling=[]
        for j,i in enumerate(active):
            r=records[i];age=ages[j];adaptive=policy.mode in ("turn","direct")
            candidate=adaptive and 3<=age<H
            r["scores"].append(float(score[j]) if candidate else np.nan);r["latent"].append(latent[j])
            if not r["start"]:call=True
            elif rule=="donor":call=age==tapes[i][(len(r["start"])-1)%len(tapes[i])]
            elif rule=="at8" or not adaptive:call=age==8
            else:call=age==H or candidate and score[j]>policy.receipt["source"]["threshold"]
            if call:calling.append(j)
        if calling:
            js=np.asarray(calling)
            noise=np.stack([random_field(cases[active[j]],t) for j in js])
            plans=np.asarray(policy.motor(policy.params,prefix[js],mask[js],noise))
            for k,j in enumerate(js):
                i=active[j];held[i]=plans[k];issued[i]=encoder.physical(plans[k]);origin[i]=t
                records[i]["start"].append(t);records[i]["plans"].append(issued[i].copy())
        for i in active:
            prev[i]=issued[i,t-origin[i]];records[i]["a"].append(prev[i].copy())
        for i,o in zip(active,executor.map(lambda i:envs[i].step(prev[i]),active)):obs[i]=o
    for i,c in enumerate(cases):
        r=records[i];move=None
        if c["dy"]:
            envs[i]._send(dict(cmd="shift_receipt"));move=envs[i]._recv()
        path=out/filenames[i];tmp=path.with_suffix(".part")
        r["latent"]=np.array(r["latent"],dtype=np.float16)
        with tmp.open("wb") as f:
            np.savez_compressed(f,**r,case=json.dumps(c),initial=first[i],instruction=tasks[i],mode=policy.mode,
                                rule=rule,variant=variant or policy.mode,success=bool(obs[i].get("done")),steps=len(r["a"]),donor_intervals=tapes[i],
                                donor_sha=links[i],model_sha=policy.receipt["sha256"],movement=json.dumps(move))
        tmp.replace(path);print("saved",path.name,flush=True)
        if captures[i] is not None:
            captures[i].publish(first[i], len(r["a"]), bool(obs[i].get("done")))


def main(shard=0,workers=1,extended=0):
    while not (ROOT/"normalization.json").exists():time.sleep(5)
    enc=Encoded(json.loads((ROOT/"normalization.json").read_text()));protocol=json.loads((ROOT/"native_protocol.json").read_text())
    policies={};lanes=4
    for seed in (11,22,33):
        stages=[(600,"balanced"),(2400,"nominal"),(9600,"full")] if seed==11 else [(9600,"balanced"),(9600,"full")]
        if extended:
            stages=([(19200,"balanced")] if seed==11 else [])+[(38400,"full")]
        for step,scope in stages:
            out=ROOT/"native"/f"step{step}_seed{seed}";out.mkdir(parents=True,exist_ok=True)
            for split in (("final","stress") if scope=="full" else ("final",)):
                cases=protocol[split]["cases"]
                if scope=="balanced":cases=[c for c in cases if c["task"] in (0,4)]
                groups=list(dict.fromkeys((c["suite"],c["task"],c["disturbance"]) for c in cases))
                owned=set(groups[shard::workers])
                cases=[c for c in cases if (c["suite"],c["task"],c["disturbance"]) in owned]
                server=ROOT/("sim_server.py" if split=="final" else "stress_server.py");envs=[]
                try:
                    envs=[Sim(29600+100*extended+16*shard+i,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(server),log=str(ROOT/f"engine{extended}_{shard}_{i}.log")) for i in range(lanes)]
                    with ThreadPoolExecutor(lanes) as executor:
                        schedule=[(m,"live") for m in MODES]+([("turn","at8"),("turn","donor")] if step>=2400 else [])
                        for mode,rule in schedule:
                            path=ROOT/"runs"/f"{mode}_{seed}"/f"step{step}.msgpack"
                            while not path.with_suffix(".json").is_file():time.sleep(5)
                            if mode not in policies:policies[mode]=Policy(mode,11)
                            p=policies[mode];p.load(path)
                            todo=[]
                            for c in cases:
                                target=out/f"{c['id']}_{mode}_{rule}.npz"
                                if target.exists():continue
                                if rule=="donor":
                                    peer=out/f"{c['donor']}_{mode}_live.npz"
                                    with np.load(peer) as z:available=len(z["start"])>=2
                                    if not available:
                                        target.with_suffix(".unavailable").write_text(c["donor"]);continue
                                todo.append(c)
                            for lo in range(0,len(todo),lanes):
                                run_batch(p,enc,envs,executor,todo[lo:lo+lanes],out,rule)
                finally:
                    for env in envs:env.close()
    marker="extended_shard" if extended else "shard"
    (ROOT/f"{marker}{shard}.complete").touch()

if __name__=="__main__":
    import fcntl
    import sys
    os.environ["BASE_SIM_SERVER"]=str(ROOT/"sim_server.py")
    args=list(map(int,sys.argv[1:]))
    if len(args)>2 and args[2]:
        with (ROOT/f"extended_{args[0]}.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (ROOT/f"extended_shard{args[0]}.complete").exists():main(*args)
    else:
        main(*args)

