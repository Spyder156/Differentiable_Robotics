"""Paired native teacher futures with a shared observed prefix and two paid refresh times."""
from collections import deque
import hashlib
import json
import os

import numpy as np

from common import ROOT,Motor,array_sha,past_rows,write_array
from sim_client import Sim


def cases():
    for task in (0,4,2,6,8,1,3,5,7,9):
        for suite in ("spatial","object","goal"):
            for layout in (17,36,7):
                key=f"{suite}_t{task:02d}_i{layout:02d}"
                code=hashlib.sha256(("teacher/source/"+key).encode()).digest()
                for stratum in ("clean","jaw","push"):
                    yield dict(id=key+"_"+stratum,suite=suite,task=task,layout=layout,stratum=stratum,
                               origin=10*(2+code[0]%7),age=5+code[1]%4,axis=code[2]%2,
                               sign=1 if code[3]%2 else -1,split="validation" if layout==7 else "train")


def run(env,motor,c,arm,folder):
    obs=env.fresh_reset(c["suite"],c["task"],c["layout"])
    goal=obs["task"];horizon=obs["max_steps"]
    scene=f"{c['suite']}/{c['task']}/{c['layout']}/11"
    initial=[env.fingerprint(),*(array_sha(obs[k]) for k in ("img","wrist","state"))]
    first=c["origin"]+c["age"];join=first+10
    replacement=first if arm=="now" else c["origin"]+10
    history=deque(maxlen=9);prev=np.zeros(7,np.float32)
    commands=[];actions=[];starts=[];plans=[];states=[];signatures=[];rgb=[];wrist=[];frames=[];sampled=False
    for tick in range(horizon+1):
        states.append(obs["state"])
        signatures.append([array_sha(obs[k]) for k in ("img","wrist","state")])
        if tick%8==0 or tick in (first,c["origin"]) or tick==horizon or obs.get("done"):
            rgb.append(obs["img"][::4,::4].copy());wrist.append(obs["wrist"][::4,::4].copy());frames.append(tick)
        if tick==horizon or obs.get("done"):break
        history.append((obs,prev.copy()))
        if tick==first:
            sampled=True
            obs_seq,commands_seq=zip(*past_rows(history))
            # The decoded plan, every photograph and applied prefix are the same between the two real source choices.
            if arm=="now":
                feat,text=motor.features([motor.frame(x,goal) for x in obs_seq])
                write_array(folder/(c["id"]+"_observation.npz"),vision=feat,text=text,q=[x["state"] for x in obs_seq],
                            previous=commands_seq,plan=plans[-1],age=c["age"],scene=json.dumps(c),
                            source_views=[(array_sha(x["img"]),array_sha(x["wrist"])) for x in obs_seq])
        call=(tick%10==0 and tick<=c["origin"]) or tick==replacement or (tick>=join and (tick-join)%8==0)
        if call:
            plans.append(motor.plan(obs,goal,scene,tick));starts.append(tick)
        command=plans[-1][tick-starts[-1]].copy()
        actual=command.copy()
        if c["origin"]<tick<first:
            if c["stratum"]=="jaw":actual[-1]=-1.
            elif c["stratum"]=="push":
                actual[:3]=0
                actual[c["axis"]]=.8*c["sign"]
        commands.append(command);actions.append(actual);prev=command
        obs=env.step(actual)
    write_array(folder/(c["id"]+"_"+arm+".npz"),case=json.dumps(c),arm=arm,success=bool(obs.get("done")),steps=len(actions),
                candidate=first,join=join,reached=sampled,initial=initial,starts=starts,plans=plans,q=states,
                command=commands,a=actions,signatures=signatures,frames=frames,front=rgb,wrist=wrist,instruction=goal)


def main():
    folder=ROOT/"source";folder.mkdir(exist_ok=True)
    roster=list(cases())
    spec=ROOT/"roster.json";text=json.dumps(roster,indent=2)+"\n"
    if spec.exists():assert spec.read_text()==text
    else:spec.write_text(text)
    motor=Motor()
    env=Sim(28801,venv="/opt/aktok_recovery_sim/venv/bin/python",server="/workspace/fair_reference/sim_server.py",log=str(ROOT/"env.log"))
    try:
        for c in roster:
            for arm in ("now","wait"):
                if (folder/(c["id"]+"_"+arm+".npz")).exists():continue
                run(env,motor,c,arm,folder)
            print("paired",c["id"],flush=True)
    finally:env.close()
    (ROOT/"source.complete").touch()

if __name__=="__main__":main()

