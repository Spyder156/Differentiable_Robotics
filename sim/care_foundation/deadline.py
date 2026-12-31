"""Check every discordant completion for late success under a separately labeled time budget."""
import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np
import torch
from common import Motor, array_sha
from observer import Observer
from rollout import PROTOCOL, packets, representation
from sim_client import Sim

ROOT=Path(__file__).resolve().parent


def follow(env,motor,net,model,threshold,split,suite,task,layout,arm):
    name=f"{suite}_t{task}_i{layout}.npz"
    with np.load(ROOT/"outputs"/split/arm/name) as original:
        actions=original["actions"]
        goal=bool(original["success"])
        if goal:return dict(on_time=True,steps=len(actions),extension_steps=0)
        signature=original["initial"].tolist()
        frames=original["front"]
        wrists=original["wrist"]
    key=f"{suite}/{task}/{layout}/{PROTOCOL['draw']}"
    obs=env.fresh_reset(suite,task,layout)
    assert [env.fingerprint(),*(array_sha(obs[k]) for k in ("img","wrist","state"))]==signature
    horizon=obs["max_steps"]
    assert len(actions)==horizon
    instruction=obs["task"];prev=np.zeros(7,"f");history=deque(maxlen=9);plan=None
    for t,a in enumerate(actions):
        assert not obs.get("done",False)
        history.append((obs,prev.copy()))
        if t%16==0:
            assert np.array_equal(obs["img"][::2,::2],frames[t//16])
            assert np.array_equal(obs["wrist"][::2,::2],wrists[t//16])
        if t==horizon-(horizon%8) and horizon%8:
            plan=motor.plan(obs,instruction,key,t)
            assert np.array_equal(plan[:horizon%8],actions[t:])
        prev=a;obs=env.step(a)
    assert not obs.get("success")
    extended=horizon+horizon//4
    decisions=[]
    for t in range(horizon,extended):
        history.append((obs,prev.copy()))
        age=t%8
        if age==0:
            plan=motor.plan(obs,instruction,key,t)
        if age==4:
            normal,slow=packets(plan)
            take=False
            if arm=="learned":
                x=representation(motor,net,history,instruction,plan)
                take=bool((x-model["mean"])/model["scale"]@model["weight"]+model["bias"]>threshold)
            tail=slow if take else normal
            decisions.append(int(take))
        prev=plan[age] if age<4 else tail[age-4]
        obs=env.step(prev)
        if obs["success"]:break
    return dict(on_time=False,late_success=bool(obs["success"]),steps=len(actions),extension_steps=t+1-horizon,
                extra_limit=extended-horizon,extra_pulses=sum(decisions))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("test","confirmation"))
    args=p.parse_args();split=args.split
    root=ROOT/"outputs"/split
    layouts=PROTOCOL["splits"]["test"] if split=="test" else json.loads((ROOT/"confirmation.json").read_text())["layouts"]
    cases=[]
    for layout in layouts:
        for task in PROTOCOL["tasks"]:
            for suite in PROTOCOL["suites"]:
                name=f"{suite}_t{task}_i{layout}.npz"
                with np.load(root/"fixed"/name) as a,np.load(root/"learned"/name) as b:
                    if bool(a["success"])!=bool(b["success"]):cases.append((suite,task,layout))
    torch.set_num_threads(1)
    selected=json.loads((ROOT/"selection.json").read_text())["selected"]
    with np.load(ROOT/(selected["model"]+".npz")) as f:model=dict(f)
    ck=torch.load(ROOT/"turn.pt",map_location="cpu",weights_only=False)
    net=Observer(ck["vision_dim"],ck["text_dim"],"turn");net.load_state_dict(ck["state"]);net.eval()
    motor=Motor();env=Sim(28735,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(ROOT/"sim_server.py"),log=str(ROOT/"deadline_env.log"))
    try:
        rows=[]
        for suite,task,layout in cases:
            arms={a:follow(env,motor,net,model,selected["threshold"],split,suite,task,layout,a) for a in ("fixed","learned")}
            rows.append(dict(suite=suite,task=task,layout=layout,arms=arms))
        (ROOT/(split+"_deadline.json")).write_text(json.dumps(dict(cases=rows,diagnostic="25% extra controls after sealed nominal horizon; report outside benchmark."),indent=2))
    finally:env.close()


if __name__=="__main__":
    main()
