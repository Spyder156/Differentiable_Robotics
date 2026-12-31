"""Execute a released pi05 chunk with paired, goal-conditioned INERTIA refiners."""
import hashlib
import json
import time
from collections import deque
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation
from sim_client import Sim
from train import Camera, CameraTail, InertiaRefiner, digest, features, words, write_json

ROOT=Path(__file__).resolve().parent
SCRIPTS=Path("/workspace/attention_native/code")
OUT=ROOT/"native"
VENV="/opt/aktok_recovery_sim/venv/bin/python"
def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
def seed_for(suite,task,layout,tick):
    raw=str(("attention-motion-v1",suite,task,layout,tick)).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8],"little")
def open_env():
    return Sim(30571,venv=VENV,server=str(SCRIPTS/"sim_server.py"),log=str(ROOT/"engine.log"))

def prepare(history):
    obs=([history[0]]*(5-len(history))+list(history))
    x=np.asarray([[np.asarray(Image.fromarray(o[k]).resize((64,64),Image.Resampling.BICUBIC)) for k in ("img","wrist")] for o in obs[::2]])
    p,q=[o["state"] for o in obs[-2:]]
    angular=(Rotation.from_rotvec(q[3:6])*Rotation.from_rotvec(p[3:6]).inv()).as_rotvec()
    robot=np.r_[q,q[:3]-p[:3],angular,abs(q[6]-q[7])-abs(p[6]-p[7])].astype("f")
    return x,robot

def correct_chunk(model,history,index,anchor):
    cam,tail,net,alpha=model
    rgb,q=prepare(history)
    images=torch.as_tensor(rgb,device="cuda").flatten(0,1)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        prefix=cam.prefix(images).reshape(1,3,2,65,768)
    cells=features(tail,prefix)
    pp=torch.as_tensor(anchor,device="cuda")[None]
    pred,_,z=net((cells,torch.tensor([index],device="cuda")),torch.tensor(q,device="cuda")[None],pp)
    plan=(pp+alpha*(pred[:,-1]-pp))[0].cpu().numpy()
    unit=torch.nn.functional.normalize(z[:,1:]-z[:,:-1],dim=-1)
    return plan,(unit[:,1]-unit[:,0])[0].cpu().numpy()

@torch.inference_mode()
def rollout(env,con,case,model,expected,*,noise_seed=seed_for,correct=correct_chunk):
    suite,task,layout=case
    obs=env.fresh_reset(suite,task,layout)
    assert layout<obs["n_init"]
    initial=[env.fingerprint(),*(sha(obs[k]) for k in ("img","wrist","state"))]
    if expected is not None and initial!=expected:
        raise ValueError("Initial-state mismatch")
    prompt=obs["task"]
    lookup=json.loads((ROOT/"tasks.json").read_text())
    canon=lambda s:" ".join(s.lower().replace("_"," ").split())
    index=next(int(i) for i,s in lookup.items() if canon(s)==canon(prompt))
    horizon=obs["max_steps"];history=deque(maxlen=5)
    actions=[];base=[];plans=[];ticks=[];turn=[];frame=[];t_motor=[];t_obs=[]
    for t in range(horizon):
        if obs.get("done"):break
        history.append(obs)
        if t%8==0:
            frame.append(np.stack([obs[k] for k in ("img","wrist")]))
            tm=time.perf_counter()
            con.send(dict(img=obs["img"],wrist=obs["wrist"],state=obs["state"],task=prompt,seed=noise_seed(*case,t)))
            anchor=np.asarray(con.recv(),dtype="f")
            if anchor.shape!=(10,7) or not np.isfinite(anchor).all():raise ValueError("Invalid motor proposal")
            t_motor.append(time.perf_counter()-tm);base.append(anchor);ticks.append(t)
            tm=time.perf_counter();plan=anchor
            if model is not None:
                plan,bend=correct(model,history,index,anchor)
                turn.append(bend)
            if not np.isfinite(plan).all():raise ValueError("Nonfinite command")
            plans.append(plan);t_obs.append(time.perf_counter()-tm)
        command=plan[t%8].copy()
        actions.append(command);obs=env.step(command)
    return dict(initial=initial,task_id=index,prompt=prompt,actions=actions,base=base,plans=plans,
                success=bool(obs.get("success")),horizon=horizon,ticks=ticks,frames=frame,turn=turn,
                motor_seconds=t_motor,observer_seconds=t_obs,terminal=[sha(obs[k]) for k in ("img","wrist","state")])

def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    cam=Camera(ROOT).cuda().eval()
    modes={"stock":None}
    for name in ("frozen","joint"):
        file=ROOT/"fit"/f"{name}_11.pt";info=json.loads(file.with_suffix(".json").read_text())
        if digest(file)!=info["checkpoint_sha256"]:raise ValueError("Checkpoint integrity failure")
        saved=torch.load(file,weights_only=True,map_location="cuda")
        net=InertiaRefiner(words(ROOT)).cuda().eval();net.load_state_dict(saved["net"])
        # Each arm owns its terminal block. The immutable prefix is shared.
        import copy
        tail=copy.deepcopy(CameraTail(cam)).cuda().eval()
        if saved["tail"] is not None:tail.load_state_dict(saved["tail"])
        modes[name]=None if saved["alpha"]==0 else (cam,tail,net,saved["alpha"])
        if saved["alpha"]==0:modes[name+"_full"]=(cam,tail,net,1.)
    env=open_env()
    con=Client(str(ROOT/"motor.sock"),family="AF_UNIX")
    try:
        for layout in (17,38,46):
            for suite in ("spatial","object","goal","10"):
                for task in (0,8):
                    case=(suite,task,layout);key=f"{suite}_{task}_{layout}";expected=None
                    for mode,m in modes.items():
                        dest=OUT/f"{key}_{mode}.npz"
                        if mode!="stock" and m is None:
                            write_json(dest.with_suffix(".alias"),dict(source=f"{key}_stock.npz",reason="source-selected exact zero residual"))
                            continue
                        if not dest.exists():
                            try:row=rollout(env,con,case,m,expected)
                            except ValueError as exc:
                                if str(exc)!="Initial-state mismatch":raise
                                env.close();env=open_env()
                                row=rollout(env,con,case,m,expected)
                            tmp=dest.with_suffix(".part")
                            with tmp.open("wb") as f:np.savez_compressed(f,**row)
                            tmp.replace(dest)
                            print(key,mode,int(row["success"]),len(row["actions"]),flush=True)
                        if mode=="stock":
                            with np.load(dest) as z:expected=z["initial"].tolist()
        write_json(ROOT/"native_complete.json",dict(starts=24,modes=list(modes)))
    finally:
        con.send(None);con.close();env.close()

if __name__=="__main__":main()
