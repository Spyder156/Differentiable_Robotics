"""Exchange small and released motors at a fixed time on the same native source states."""
from collections import deque
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import torch

from model import Expert,H,L,words
from native import innovation,pixels,signature
from sim_client import Sim

ROOT=Path("/workspace/fair_correction")
BASE=Path("/workspace/fair_flow")
MODES=("fixed","direct","turn")
BRANCHES=("mini","teacher","mini_teacher","teacher_mini")
PIVOT=64


def roster():
    for task in (0,4,2,6,8,1,3,5,7,9):
        for si,suite in enumerate(("spatial","object","goal")):
            for li,layout in enumerate((17,36,7)):
                yield dict(suite=suite,task=task,init=layout,id=f"{suite}_t{task:02d}_i{layout:02d}",
                           mode=MODES[(task+si+li)%3],split="validation" if layout==7 else "train")


def teacher(con,case,obs,t,instruction):
    key=f"fair-motion/{case['suite']}/{case['task']}/{case['init']}/11/{t}"
    seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"little")
    con.send(dict(img=obs["img"],wrist=obs["wrist"],state=obs["state"],task=instruction,seed=seed))
    return con.recv()


@torch.inference_mode()
def execute(env,con,model,c,branch):
    obs=env.fresh_reset(c["suite"],c["task"],c["init"])
    instruction,horizon=obs["task"],obs["max_steps"]
    text=torch.tensor([words(instruction)],device="cuda")
    initial=[env.fingerprint(),*(signature(obs[k]) for k in ("img","wrist","state"))]
    prev=np.zeros(7,"f");history=deque(maxlen=2*L-1);active=None;origin=0
    acts=[];q=[];views=[];sig=[];owners=[];starts=[];allplans=[];labels=[];label_t=[];shadow_calls=0
    parts=branch.split("_")
    for t in range(horizon+1):
        q.append(obs["state"]);sig.append([signature(obs[k]) for k in ("img","wrist","state")])
        rgb=np.stack([pixels(obs[k]) for k in ("img","wrist")])
        views.append(rgb)
        if obs.get("done") or t==horizon:break
        who=parts[0] if t<PIVOT else parts[-1]
        switch=t==0 or owners[-1]!=who
        with torch.autocast("cuda",dtype=torch.bfloat16):
            v=model.vision(torch.from_numpy(rgb).cuda())
            history.append((v,torch.as_tensor(obs["state"],device="cuda"),torch.as_tensor(prev,device="cuda")))
            seq=([history[0]]*(2*L-1-len(history))+list(history))[::2]
            args=[torch.stack(k)[None] for k in zip(*seq)]
            h=model.history(*args,text)
            age=t-origin
            if switch:call=True
            elif who=="teacher" or model.mode=="fixed":call=age==10
            elif age==H:call=True
            elif age<3:call=False
            else:call=float(model.score(h,active,torch.tensor([age],device="cuda"),launch))>float(model.threshold)
            want_label=len(parts)==2 and t%4==0
            answer=None
            if want_label or (call and who=="teacher"):
                answer=teacher(con,c,obs,t,instruction)
                if want_label:
                    label_t.append(t);labels.append(answer)
                    shadow_calls+=int(not (call and who=="teacher"))
            if call:
                starts.append(t);origin=t
                if who=="teacher":plan=answer
                else:
                    launch=h[:,-1].clone()
                    active=model.physical(model.forecast(launch,innovation(c,t,"cuda"),4))
                    plan=active[0].float().cpu().numpy()
                # Store the native plan length separately. Padding is never a training target.
                stored=np.zeros((H,7),"f");stored[:len(plan)]=plan;allplans.append(stored)
            prev=allplans[-1][t-origin];owners.append(who);acts.append(prev.copy())
        obs=env.step(prev)
    return dict(case=json.dumps(c),branch=branch,initial=initial,instruction=instruction,a=acts,q=q,views=views,
                signatures=sig,owners=owners,starts=starts,plans=allplans,shadow=shadow_calls,label_t=label_t,
                labels=np.asarray(labels,dtype="f").reshape(-1,10,7),success=bool(obs.get("done")),steps=len(acts))


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("high")
    out=ROOT/"source";out.mkdir(exist_ok=True)
    models={}
    for mode in MODES:
        m=Expert(mode).cuda().eval()
        m.load_state_dict(torch.load(BASE/"runs"/(mode+"_11")/"step9600.pt",map_location="cpu",weights_only=True)["weights"])
        models[mode]=m
    env=Sim(28895,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(BASE/"sim_server.py"),log=str(ROOT/"source_env.log"))
    con=Client(str(ROOT/"policy.sock"),family="AF_UNIX")
    try:
        for c in roster():
            for branch in BRANCHES:
                target=out/(c["id"]+"_"+branch+".npz")
                if target.exists():continue
                result=execute(env,con,models[c["mode"]],c,branch)
                with target.with_suffix(".part").open("wb") as stream:np.savez_compressed(stream,**result)
                target.with_suffix(".part").replace(target)
            print("quartet",c["id"],flush=True)
    finally:
        con.send(None);con.close();env.close()
    (ROOT/"source.complete").touch()


if __name__=="__main__":main()

