"""Paired whole-task evaluation of the full released velocity-field adapters."""
import hashlib
import json
import time
from collections import deque
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from adapter import Adapter
from cache import ROOT,save
from network import Camera,CameraTail
from sim_client import Sim
from train import read_words,write_json

def fingerprint(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def start_env():
    return Sim(30741,venv="/opt/aktok_recovery_sim/venv/bin/python",server="/workspace/attention_native/code/sim_server.py",log=str(ROOT/"env.log"))

@torch.inference_mode()
def trace(env,con,case,mode,model,cam,tail,goal_ids,initial):
    suite,task,layout=case
    obs=env.fresh_reset(suite,task,layout)
    assert layout<obs["n_init"]
    start=[env.fingerprint(),*(fingerprint(obs[k]) for k in ("img","wrist","state"))]
    if initial is not None and initial!=start:raise ValueError("Initial-state mismatch")
    goal=obs["task"];index=goal_ids[" ".join(goal.lower().replace("_"," ").split())]
    history=deque(maxlen=9);previous=np.zeros(7,"f");actions=[];plans=[];ticks=[];latency=[];vision_ms=[];front=[];wrist=[]
    for tick in range(obs["max_steps"]):
        if obs.get("done"):break
        history.append((obs,previous))
        if tick%8==0:
            key=("attention-expert",suite,task,layout,tick)
            seed=int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8],"little")
            proposal=dict(mode=mode,goal=goal,img=obs["img"],wrist=obs["wrist"],q=obs["state"],seed=seed,check=case==("spatial",0,12) and tick==0 and mode=="stock")
            now=time.perf_counter()
            if model:
                net,alpha=model;rows=([history[0]]*(9-len(history))+list(history))[::2]
                v=torch.from_numpy(np.asarray([[np.asarray(Image.fromarray(o[k]).resize((64,64),Image.Resampling.BICUBIC)) for k in ("img","wrist")] for o,a in rows])).cuda()
                s=torch.from_numpy(np.asarray([np.r_[o["state"],a] for o,a in rows],dtype="f")).cuda()
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    visual=tail(cam.prefix(v.flatten(0,1))).reshape(1,5,2,4,384)
                gain,bias=net.context(visual,s[None],torch.tensor([index],device="cuda"))
                proposal.update(alpha=alpha,gain=gain[0].cpu().numpy(),shift=bias[0].cpu().numpy())
            vision_ms.append(1000*(time.perf_counter()-now))
            t=time.perf_counter();con.send(proposal);p=con.recv()
            latency.append(1000*(time.perf_counter()-t))
            ticks.append(tick);plans.append(p);front.append(obs["img"][::2,::2]);wrist.append(obs["wrist"][::2,::2])
        previous=p[tick%8].copy();actions.append(previous);obs=env.step(previous)
    return dict(initial=start,goal=goal,task_id=index,success=bool(obs.get("success")),actions=actions,plans=plans,ticks=ticks,vision_ms=vision_ms,motor_ms=latency,front=front,wrist=wrist)

def main():
    torch.set_num_threads(2);out=ROOT/"native";out.mkdir(exist_ok=True)
    params=ROOT/"native_params";params.mkdir(exist_ok=True)
    modes={"stock":None};zero=[]
    for mode in ("current","state","turn"):
        stem=ROOT/"fit"/f"{mode}_11"
        info=json.loads(stem.with_suffix(".json").read_text())
        if hashlib.sha256(stem.with_suffix(".pt").read_bytes()).hexdigest()!=info["sha256"]:raise ValueError(stem)
        if info["alpha"]==0:zero.append(mode)
        path=stem.with_suffix(".last" if mode in zero else ".pt")
        ck=torch.load(path,weights_only=True,map_location="cpu")
        net=Adapter(ck["dim"],read_words(),mode).cuda().eval();net.load_state_dict(ck["state"])
        label=(mode+"_full") if mode in zero else mode
        modes[label]=(net,ck["alpha"])
        save(params/(label+".npz"),left=net.left.detach().cpu().numpy(),right=net.right.detach().cpu().numpy())
    cam=Camera(ROOT).cuda().eval();tail=CameraTail(cam).cuda().eval()
    goal_ids={" ".join(v.lower().replace("_"," ").split()):int(k) for k,v in json.loads((ROOT/"tasks.json").read_text()).items()}
    env=start_env();con=Client(str(ROOT/"motor.sock"),family="AF_UNIX")
    try:
        for layout in (12,40):
            for suite in ("spatial","object","goal","10"):
                for task in range(10):
                    case=(suite,task,layout);key=f"{suite}_{task}_{layout}";initial=None
                    for mode,m in modes.items():
                        if mode.endswith("_full") and layout!=12:continue
                        file=out/f"{key}_{mode}.npz"
                        if not file.exists():
                            try:row=trace(env,con,case,mode,m,cam,tail,goal_ids,initial)
                            except ValueError as e:
                                if str(e)!="Initial-state mismatch":raise
                                env.close();env=start_env();row=trace(env,con,case,mode,m,cam,tail,goal_ids,initial)
                            save(file,**row)
                            print(key,mode,int(row["success"]),len(row["actions"]),flush=True)
                        if mode=="stock":
                            with np.load(file) as f:initial=f["initial"].tolist()
                            for alias in zero:write_json(out/f"{key}_{alias}.alias",dict(source=file.name))
        write_json(ROOT/"native_complete.json",dict(starts=80,physical_modes=list(modes),exact_stock_alias=zero))
    finally:con.send(None);con.close();env.close()

if __name__=="__main__":main()
