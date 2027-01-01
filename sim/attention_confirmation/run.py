"""Independent confirmation on all tasks with a fixed physical cadence and noise stream."""
import argparse
import copy
import os
import time
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from cameras import cells,Head,load_camera
from network import Camera,CameraTail,InertiaRefiner
from train import words,write_json
import pilot_native as sim

ROOT=Path(__file__).resolve().parent
PRIMARY=("stock","frozen_025","joint_050","joint_025","frozen_050")
CAMERAS=tuple(f"camera_{backbone}_{context}" for backbone in ("dino","inertia") for context in ("current","history"))
REPLICATION=("stock","frozen_22","joint_22","frozen_33","joint_33")
def noise_seed(*case):
    return int.from_bytes(hashlib.sha256(str(("attention-confirm-v1",*case)).encode()).digest()[:8],"little")

def correct(model,history,index,anchor):
    if model[0]=="pilot":return sim.correct_chunk(model[1:],history,index,anchor)
    _,backbone,net,alpha,context=model
    rgb,q=sim.prepare(history)
    pixels=torch.as_tensor(rgb,device="cuda")
    x=cells(backbone,pixels.flatten(0,1)).reshape(1,3,2,4,1536).half()
    if context=="current":x=x[:,-1:].expand(-1,3,-1,-1,-1)
    p=torch.as_tensor(anchor,device="cuda")[None]
    pred,_,z=net((x,torch.tensor([index],device="cuda")),torch.tensor(q,device="cuda")[None],p)
    t=F.normalize(z[:,1:]-z[:,:-1],dim=-1)
    return (p+alpha*(pred[:,-1]-p))[0].cpu().numpy(),(t[:,1]-t[:,0])[0].cpu().numpy()

def state(file):
    meta=json.loads(file.with_suffix(".json").read_text())
    if hashlib.sha256(file.read_bytes()).hexdigest()!=meta["checkpoint_sha256"]:raise ValueError(file)
    return torch.load(file,map_location="cpu",weights_only=True)

def models():
    cam=Camera(ROOT).cuda().eval();vocab=words(ROOT)
    modes={"stock":None}
    for seed in (11,22,33):
        for kind in ("frozen","joint"):
            ck=state(ROOT/"fit"/f"{kind}_{seed}.pt")
            net=InertiaRefiner(vocab).cuda().eval();net.load_state_dict(ck["net"])
            tail=copy.deepcopy(CameraTail(cam)).cuda().eval()
            if ck["tail"] is not None:tail.load_state_dict(ck["tail"])
            choices=[(f"{kind}_025",.25),(f"{kind}_050",.5)] if seed==11 else [(f"{kind}_{seed}",ck["alpha"])]
            for name,alpha in choices:modes[name]=("pilot",cam,tail,net,alpha) if alpha else None
    for kind in ("inertia","dino"):
        backbone=cam.backbone if kind=="inertia" else load_camera(ROOT,kind)
        for ctx in ("current","history"):
            ck=state(ROOT/"cameras"/f"{kind}_{ctx}"/"fit/frozen_11.pt")
            net=Head(vocab).cuda().eval();net.load_state_dict(ck["net"])
            modes[f"camera_{kind}_{ctx}"]=("camera",backbone,net,ck["alpha"],ctx) if ck["alpha"] else None
    return modes

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--port',type=int,default=31720);parser.add_argument('--socket',default='/workspace/attention_native/pi.sock')
    args=parser.parse_args()
    if not 0<=args.shard<args.shards:raise ValueError('Invalid shard')
    torch.set_num_threads(1);modes=models();folder=ROOT/"native";folder.mkdir(exist_ok=True)
    def new_env():
        return sim.Sim(args.port,venv=sim.VENV,server=str(ROOT/'sim_server.py'),log=str(ROOT/f'engine{args.shard}.log'))
    env=new_env();con=Client(args.socket,family="AF_UNIX")
    try:
        for layout in (6,48,21,35,31):
            roster=REPLICATION if layout==31 else PRIMARY+(CAMERAS if layout in (6,48) else ())
            for suite in ("spatial","object","goal","10"):
                for task in range(10):
                    if (task+('spatial','object','goal','10').index(suite))%args.shards!=args.shard:continue
                    case=(suite,task,layout);prefix=f"{suite}_{task}_{layout}";expected=None
                    for name in roster:
                        m=modes[name];path=folder/f"{prefix}_{name}.npz"
                        if m is None and name!="stock":
                            write_json(path.with_suffix(".alias"),dict(source=f"{prefix}_stock.npz"));continue
                        if not path.exists():
                            for attempt in range(40):
                                try:
                                    row=sim.rollout(env,con,case,m,expected,noise_seed=noise_seed,correct=correct)
                                    break
                                except ValueError as exc:
                                    if str(exc)!="Initial-state mismatch" or attempt==39:raise
                                    print("Recreate unmatched initial observation",case,name,attempt+1,flush=True)
                                    env.close();env=new_env()
                            tmp=path.with_suffix(".part")
                            with tmp.open("wb") as f:np.savez_compressed(f,**row)
                            tmp.replace(path)
                            print(prefix,name,int(row["success"]),len(row["actions"]),flush=True)
                        if name=="stock":
                            with np.load(path) as z:expected=z["initial"].tolist()
            write_json(ROOT/f"layout_{layout}_shard{args.shard}.json",dict(layout=layout,shard=args.shard,shards=args.shards,arms=roster))
        write_json(ROOT/f"shard{args.shard}.json",dict(shard=args.shard,shards=args.shards))
    finally:con.close();env.close()
if __name__=="__main__":main()
