"""Calibrate a renewable inquiry policy on source observations, then evaluate frozen clocks."""
from collections import deque
from pathlib import Path
import json
import os
import time

import numpy as np
import torch

from common import ROOT,Motor,array_sha,sha,write_array,past_rows
from observer import Observer
from sim_client import Sim

PRIMARY=Path("/workspace/fair_reference")


def observers():
    models={}
    for clock in ("turn","direct"):
        ck=torch.load(ROOT/(clock+".pt"),map_location="cpu",weights_only=True)
        net=Observer(ck["vision_dim"],ck["text_dim"],clock);net.load_state_dict(ck["state"])
        models[clock]=net.eval()
    return models


def new_env(stress,port):
    exe="/opt/aktok_recovery_sim/venv/bin/python"
    os.environ["BASE_SIM_SERVER"]=str(PRIMARY/"sim_server.py")
    return Sim(port,venv=exe,server=str(PRIMARY/("stress_server.py" if stress else "sim_server.py")),log=str(ROOT/"deploy_env.log"))


def scene(c):
    return f"{c['suite']}/{c['task']}/{c['init']}/{c.get('draw',11)}"


@torch.inference_mode()
def calibrate(motor,models):
    folder=ROOT/"calibration";folder.mkdir(exist_ok=True)
    cases=[(s,i) for i in (0,4) for s in ("spatial","object","goal")]
    # Measure proxies on fixed-eight source trajectories with real released shadow forecasts at every time.
    env=new_env(False,28803)
    tables={k:[] for k in models}
    try:
        for suite,idx in cases:
            cached=folder/f"{suite}_t{idx:02d}.npz"
            if not cached.exists():
                c=dict(suite=suite,task=idx,init=7)
                obs=env.fresh_reset(suite,idx,7);task=obs["task"]
                v=[];text=[];q=[];previous=[];plans=[];cmd=np.zeros(7,np.float32)
                for t in range(obs["max_steps"]):
                    v0,p=motor.features([motor.frame(obs,task)])
                    v.append(v0[0]);text.append(p[0]);q.append(obs["state"]);previous.append(cmd.copy())
                    plans.append(motor.plan(obs,task,scene(c),t))
                    cmd=plans[t-t%8][t%8]
                    obs=env.step(cmd)
                    if obs["done"]:break
                write_array(cached,vision=v,text=text,q=q,prev=previous,plans=plans)
            with np.load(cached) as z:
                values=[torch.from_numpy(z[k]) for k in ("vision","text","q","prev","plans")]
            v,p,q,prev,plan=values
            for name,net in models.items():
                logits=np.full((len(q),10),np.nan,dtype="f")
                for age in range(3,10):
                    for t in torch.arange(age,len(q)).split(48):
                        hist=(t[:,None]+torch.arange(-8,1,2)[None]).clamp_min(0)
                        scores=net(v[hist],p[hist],q[hist],prev[hist],plan[t-age],torch.full_like(t,age))[0]
                        logits[t.numpy(),age]=scores.numpy()
                tables[name].append(logits)
    finally:env.close()
    output={}
    for name,scenes in tables.items():
        desired=sum((len(x)+7)//8 for x in scenes)
        candidates=np.unique(np.quantile(np.concatenate([m[np.isfinite(m)] for m in scenes]),np.linspace(0,1,301)))
        candidates=np.r_[candidates[0]-1,candidates,candidates[-1]+1]
        def count(limit):
            total=0
            for m in scenes:
                launches=[0]
                for t in range(1,len(m)):
                    age=t-launches[-1]
                    if age==10 or (age>=3 and m[t,age]>limit):launches.append(t)
                total+=len(launches)
            return total
        threshold=min((abs(count(x)-desired),float(x)) for x in candidates)[1]
        output[name]=dict(threshold=threshold,source_calls=count(threshold),fixed_calls=desired,
                          observed_controls=sum(len(m) for m in scenes),source_episodes=len(scenes),
                          model_sha=sha(ROOT/(name+".pt")))
    (ROOT/"thresholds.json").write_text(json.dumps(output,indent=2)+"\n")
    return output


@torch.inference_mode()
def run_case(env,motor,models,c,mode,thresholds,tape,*,clean_schedule=None):
    obs=env.fresh_reset(c["suite"],c["task"],c["init"]);task=obs["task"];horizon=obs["max_steps"]
    init=[env.fingerprint(),*(array_sha(obs[k]) for k in ("img","wrist","state"))]
    if c["dy"]:env._send({"cmd":"set_shift","dy":c["dy"]});assert env._recv()
    history=deque(maxlen=9);prev=np.zeros(7,"f");starts=[];plans=[];actions=[];q=[];scores=[]
    signatures=[];front=[];wrist=[];frames=[];latency=[];vision_ms=[];latent=[]
    for t in range(horizon+1):
        q.append(obs["state"]);signatures.append([array_sha(obs[k]) for k in ("img","wrist","state")])
        if t%6==0 or t==horizon or obs.get("done"):
            frames.append(t);front.append(obs["img"][::4,::4].copy());wrist.append(obs["wrist"][::4,::4].copy())
        if t==horizon or obs.get("done"):break
        age=t-starts[-1] if starts else 0;score=float("nan")
        if mode in models:
            before=time.monotonic()
            vision,prompt=motor.features([motor.frame(obs,task)])
            history.append((vision[0],prompt[0],obs["state"],prev))
            if 3<=age<10:
                args=[torch.from_numpy(np.asarray(x))[None] for x in zip(*past_rows(history))]
                val,_,_,z=models[mode](*args,torch.from_numpy(plans[-1])[None],torch.tensor([age]))
                score=float(val);latent.append((t,z[0].numpy().copy()))
            vision_ms.append(1000*(time.monotonic()-before))
            call=not starts or age==10 or (age>=3 and score>thresholds[mode]["threshold"])
        elif mode=="fixed":call=not starts or age==8
        elif mode=="donor":call=not starts or age==tape[(len(starts)-1)%len(tape)]
        if clean_schedule is not None and t<len(clean_schedule):
            call=bool(clean_schedule[t])
        scores.append(score)
        if call:
            before=time.monotonic();plans.append(motor.plan(obs,task,scene(c),t));starts.append(t)
            latency.append(time.monotonic()-before)
        prev=plans[-1][t-starts[-1]];actions.append(prev.copy())
        obs=env.step(prev)
    movement=None
    if c["dy"]:env._send(dict(cmd="shift_receipt"));movement=env._recv()
    return dict(case=json.dumps(c),initial=init,mode=mode,instruction=task,steps=len(actions),success=bool(obs.get("done")),
                q=q,signatures=signatures,front=front,wrist=wrist,frames=frames,a=actions,plans=plans,starts=starts,
                scores=scores,latency=latency,observer_ms=vision_ms,latent_tick=[u[0] for u in latent],
                evidence=np.asarray([u[1] for u in latent],dtype="f2"),donor_tape=tape or [],movement=json.dumps(movement))


def main():
    torch.set_num_threads(1)
    motor=Motor();models=observers()
    thresholds=json.loads((ROOT/"thresholds.json").read_text()) if (ROOT/"thresholds.json").exists() else calibrate(motor,models)
    protocol=json.loads((PRIMARY/"protocol.json").read_text())
    dest=ROOT/"target";dest.mkdir(exist_ok=True)
    for panel in ("final","stress"):
        env=new_env(panel=="stress",28804)
        try:
            for mode in ("fixed","turn","direct","donor"):
                for c in protocol[panel]["cases"]:
                    save=dest/(c["id"]+"_"+mode+".npz")
                    if save.exists():continue
                    tape=None;donor=""
                    if mode=="donor":
                        src=dest/(c["donor"]+"_turn.npz")
                        with np.load(src) as d:tape=np.diff(d["starts"]).astype(int).tolist()
                        if not tape:
                            (dest/(c["id"]+"_donor.unavailable")).write_text(c["donor"]);continue
                        assert 3<=min(tape)<=max(tape)<=10;donor=sha(src)
                    result=run_case(env,motor,models,c,mode,thresholds,tape)
                    write_array(save,**result,donor_sha=donor)
                    print("saved",save.name,flush=True)
        finally:env.close()
    (ROOT/"target.complete").touch()

if __name__=="__main__":main()

