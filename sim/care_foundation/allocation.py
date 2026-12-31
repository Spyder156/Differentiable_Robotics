"""Move a paid motor call earlier or later inside a fixed physical-time budget."""
from collections import deque
import json
from pathlib import Path

import numpy as np
import torch

from common import Motor, array_sha, past_rows, write_array
from observer import Observer
from rollout import PROTOCOL, uniform
from sim_client import Sim

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"allocation"


@torch.inference_mode()
def read(motor, net, history, instruction, plan):
    obs, actions = zip(*past_rows(history))
    q=np.asarray([o["state"] for o in obs])
    v,text=motor.features([motor.frame(o,instruction) for o in obs])
    args=[torch.from_numpy(np.asarray(a))[None] for a in (v,text,q,actions,plan)]
    current=[]
    def save_state(_module, inp):
        current.append(inp[0][0].numpy().copy())
    hook=net.replacement.register_forward_pre_hook(save_state)
    try:
        _,_,_,turn=net(*args,torch.tensor([4]))
    finally:
        hook.remove()
    context=np.r_[q[-1],q[-1]-q[-2],plan[4:8].ravel()]
    return np.stack((np.r_[turn[0].numpy(),context], np.r_[current[0],context])).astype("f")


def decision(score,threshold):
    i=int(np.argmax(score))
    return (4,6)[i] if score[i]>threshold else 5


def trace(env,motor,net,split,arm,layout,suite,task,weights=None,cut=0):
    name=f"{suite}_t{task}_i{layout}.npz"
    path=OUT/split/arm/name
    if path.exists():return
    path.parent.mkdir(parents=True,exist_ok=True)
    tape=[]
    if arm=="task_schedule":
        tape=json.loads((OUT/"calendar_tapes.json").read_text())["tapes"][f"{suite}_t{task}"]
        assert tape and set(tape)<=set((4,5,6))
    source=(split=="source" and arm=="fixed5")
    fork=split=="source" and arm!="fixed5"
    fork_tick=-1
    prefix_actions=None
    if fork:
        with np.load(OUT/split/"fixed5"/name) as base:
            fork_tick=int(base["chosen"][int(arm[-1])])
            prefix_actions=base["actions"][:max(0,fork_tick)].copy()
            sealed_plan=None
            if fork_tick>=0 and "sealed_plans" in base and len(base["sealed_plans"]):
                ix=int(np.flatnonzero(base["ticks"]==fork_tick)[0])
                sealed_plan=base["sealed_plans"][ix].copy()
    key=f"{suite}/{task}/{layout}/{PROTOCOL['draw']}"
    obs=env.fresh_reset(suite,task,layout)
    signature=[env.fingerprint(),*(array_sha(obs[k]) for k in ("img","wrist","state"))]
    instruction,horizon=obs["task"],obs["max_steps"]
    history=deque(maxlen=9);previous=np.zeros(7,"f")
    actions=[];starts=[];ticks=[];windows=[];xrows=[];hashes=[];fork_hash=[]
    front=[];wrist=[];sealed_plans=[];strict=True;match={}
    for t in range(horizon):
        if obs.get("done"): break
        history.append((obs,previous.copy()))
        pos=t%10
        if pos==0:
            window=5
        if pos==4:
            ticks.append(t)
            if source or weights is not None:
                x=read(motor,net,history,instruction,plan)
                if source:
                    xrows.append(x);sealed_plans.append(plan.copy())
                    hashes.append([array_sha(plan),*(array_sha(obs[k]) for k in ("img","wrist","state"))])
                elif weights is not None:
                    index=int(weights["channel"])
                    score=((x[index]-weights["mean"])/weights["scale"])@weights["weight"]+weights["bias"]
                    window=decision(score,cut)
            if fork and t==fork_tick:
                if sealed_plan is not None:
                    plan=sealed_plan
                window=4 if arm.startswith("early") else 6
                fork_hash=[array_sha(np.asarray(actions)), array_sha(plan),*(array_sha(obs[k]) for k in ("img","wrist","state"))]
            if tape:
                window=tape[(t//10)%len(tape)]
            windows.append(window)
        if pos==0 or pos==window:
            plan=motor.plan(obs,instruction,key,t)
            starts.append(t)
        if t%16==0:
            front.append(obs["img"][::2,::2].copy());wrist.append(obs["wrist"][::2,::2].copy())
        previous=plan[t-starts[-1]]
        if fork and t<fork_tick:
            previous=prefix_actions[t]
        actions.append(previous.copy())
        obs=env.step(previous)
    chosen=[-1,-1]
    if source and ticks:
        j=int(uniform(key+"/allocation")*len(ticks))
        chosen[0]=ticks[j]
        other=[(np.linalg.norm(x[0,:96]),tick) for tick,x in zip(ticks,xrows) if tick!=chosen[0]]
        if other:chosen[1]=max(other)[1]
    if fork:
        with np.load(OUT/split/"fixed5"/name) as base:
            assert np.array_equal(base["initial"], signature)
            if fork_tick>=0:
                j=int(np.flatnonzero(base["ticks"]==fork_tick)[0])
                expect=[array_sha(base["actions"][:fork_tick]),*base["hashes"][j].tolist()]
                match=dict(zip(("commands","plan","exterior","wrist","state"),[a==b for a,b in zip(fork_hash,expect)]))
                strict=all(match.values())
                if not strict:
                    print("EXCLUDED unmatched source fork",name,arm,fork_tick,match,flush=True)
    for start in range(0,(len(actions)//10)*10,10):
        assert len([s for s in starts if start<=s<start+10])==2
    write_array(path,success=bool(obs.get("success")),steps=len(actions),actions=actions,starts=starts,calls=len(starts),
                windows=windows,ticks=ticks,initial=signature,chosen=chosen,hashes=hashes,prefix=fork_hash,fork_tick=fork_tick,
                x=xrows,front=front,wrist=wrist,instruction=instruction,horizon=horizon,sealed_plans=sealed_plans,strict=strict,match=json.dumps(match))
    print(split,arm,name,int(bool(obs.get("success"))),len(actions), flush=True)


def run(env,motor,net,split,arm,weights=None,cut=0):
    layouts=PROTOCOL["reserve"] if split=="reserve" else PROTOCOL["splits"][split]
    for layout in layouts:
        for task in PROTOCOL["tasks"]:
            for suite in PROTOCOL["suites"]:
                trace(env,motor,net,split,arm,layout,suite,task,weights,cut)


def fit():
    x=[];targets=[];reference=[];rejected=[]
    for path in sorted((OUT/"source"/"fixed5").glob("*.npz")):
        with np.load(path) as b:
            reference.extend(b["x"])
            for j,tick in enumerate(b["chosen"]):
                if tick<0:continue
                ix=int(np.flatnonzero(b["ticks"]==tick)[0])
                y=[]
                for branch in ("early","late"):
                    with np.load(OUT/"source"/(branch+str(j))/path.name) as trial:
                        if "strict" in trial and not bool(trial["strict"]):
                            rejected.append(dict(case=path.name,window=j,arm=branch,fields=json.loads(str(trial["match"]))))
                            continue
                        duration=(float(b["steps"])-float(trial["steps"]))/int(b["horizon"])
                        y.append(float(trial["success"])-float(b["success"])+.15*duration)
                if len(y)==2:
                    x.append(b["x"][ix]);targets.append(y)
    (OUT/"source_pair_audit.json").write_text(json.dumps(dict(valid_windows=len(x),rejected=rejected),indent=2))
    outputs={}
    y=np.asarray(targets)
    for channel,mode in enumerate(("turn","state")):
        inputs=np.asarray(x)[:,channel].astype("d")
        mean=inputs.mean(0);scale=inputs.std(0).clip(.05);z=(inputs-mean)/scale
        bias=y.mean(0)
        w=np.linalg.solve(z.T@z+len(z)*.3*np.eye(z.shape[1]),z.T@(y-bias))
        weights=dict(mean=mean,scale=scale,bias=bias,weight=w,channel=channel)
        scores=(((np.asarray(reference)[:,channel]-mean)/scale)@w+bias).max(1)
        thresholds={str(q):float(np.quantile(scores,q)) for q in (.5,.8)}
        np.savez(OUT/(mode+".npz"),**weights)
        outputs[mode]=(weights,thresholds)
    return outputs


def totals(split,arm):
    result=dict(wins=0,n=0,steps=0,calls=0,changed=0)
    for f in (OUT/split/arm).glob("*.npz"):
        with np.load(f) as t:
            result["n"]+=1;result["wins"]+=int(t["success"])
            result["steps"]+=int(t["steps"]);result["calls"]+=int(t["calls"])
            result["changed"]+=int((t["windows"]!=5).sum())
    return result


def main():
    torch.set_num_threads(1)
    ck=torch.load(ROOT/"turn.pt",map_location="cpu",weights_only=False)
    net=Observer(ck["vision_dim"],ck["text_dim"],"turn");net.load_state_dict(ck["state"]);net.eval()
    motor=Motor()
    env=Sim(28725,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(ROOT/"sim_server.py"),log=str(ROOT/"allocation_env.log"))
    try:
        for arm in ("fixed5","early0","late0","early1","late1"):
            run(env,motor,net,"source",arm)
        candidates=fit()
        selected={}
        run(env,motor,net,"calibration","fixed5")
        for mode,(weights,thresholds) in candidates.items():
            rank=[]
            for q,cut in thresholds.items():
                arm=mode+"_"+q
                run(env,motor,net,"calibration",arm,weights,cut)
                r=totals("calibration",arm)
                rank.append(((-r["wins"],r["steps"],r["changed"],arm),cut,r))
            selected[mode]=min(rank)[1]
            (OUT/(mode+"_calibration.json")).write_text(json.dumps(rank,indent=2))
        (OUT/"selection.json").write_text(json.dumps(selected,indent=2))
        for split in ("test","reserve"):
            run(env,motor,net,split,"fixed5")
            for mode,(weights,_) in candidates.items():
                run(env,motor,net,split,mode,weights,selected[mode])
        (OUT/"complete.json").write_text(json.dumps({s:{a:totals(s,a) for a in ("fixed5","turn","state")} for s in ("test","reserve")},indent=2))
    finally:
        env.close()


if __name__=="__main__":
    main()
