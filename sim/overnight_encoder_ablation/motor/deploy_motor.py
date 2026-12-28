"""Verified causal ACT rollouts with the new ordered or static-loss camera."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from design import ARMS,SEEDS,register,sealed,sha,shared_input
from native import Controller,observe_trial,read_actor
from sensor import RegionalCamera
from vector import store


@torch.inference_mode()
def parity(root,arm):
    base=root/arm;reference=base/"sensor_pairs.npz";out=base/"motor_camera_parity.json"
    src=shared_input(root,arm)
    if out.exists():
        old=json.loads(out.read_text());assert old["reference"]==sha(reference) and old["encoder"]==src["encoder"]
        return
    assert sha(Path(os.environ["INERTIA_V1C"]))==src["encoder"]
    torch.set_float32_matmul_precision("highest");cam=RegionalCamera(base,"v1c")
    with np.load(reference) as f:
        rgb=f["rgb"];expected=f["v1c"].reshape(len(rgb),544).astype("f");ids=f["episode_tick"].tolist()
    assert len(expected)>=8
    batches=np.concatenate([cam.encode(rgb[j:j+8])for j in range(0,len(rgb),8)]).astype("f")
    singleton=np.stack([cam.encode([im])[0]for im in rgb]).astype("f")
    cos=(batches*expected).sum(1)/(np.linalg.norm(batches,axis=1)*np.linalg.norm(expected,axis=1))
    rel=float(np.linalg.norm(batches-expected)/np.linalg.norm(expected-expected.mean(0)))
    peers=float(np.max(abs(batches-singleton)))
    result=dict(reference=sha(reference),encoder=src["encoder"],projections=src["projections"],frames=len(rgb),episode_tick=ids,minimum_cos=float(cos.min()),mean_cos=float(cos.mean()),centered_relative_error=rel,maximum_absolute_error=float(abs(batches-expected).max()),peer_max_abs=peers,
                route="Measured source RGB, PIL bicubic 224, centered/scaled ImageNet pixels, eight-padded BF16 full camera and output heads; raw features rounded FP16 then projected in FP32, compact sample stored in FP16.")
    assert result["minimum_cos"]>.994 and rel<.13 and peers<.0001,result
    sealed(out,result)


def freeze(root,arm,seed):
    plan=register(root);base=root/arm;parity(root,arm)
    tag=f"{arm}_{seed}";weight=base/"models"/(tag+".pt");fit=json.loads(weight.with_suffix(".json").read_text())
    assert fit["weights"]==sha(weight) and fit["protocol"]==sha(root/"motor_protocol.json")
    lock=base/"locks"/(tag+".json")
    if not lock.exists():assert not list((base/"native").glob("*_"+tag+".npz"))
    inp=base/"inputs"
    sig=dict(arm=arm,seed=seed,checkpoint=fit["weights"],source=fit["source"],fit_receipt=sha(weight.with_suffix(".json")),camera=sha(root/"weights"/(arm+".pt")),projection=sha(base/"data/projections.npz"),calibration=sha(base/"motor_camera_parity.json"),protocol=sha(root/"motor_protocol.json"),gpu=torch.cuda.get_device_name(),
             native={f:sha(inp/f)for f in ("grasp_state.py","sim_client.py","sim_server.py","server.py","native_probe.py","dinov2_base_config.json","tasks.json","text_clip.npz")})
    sealed(lock,sig)
    return plan,tag,weight,sha(lock)


@torch.inference_mode()
def run(root,arm,seed,width=8,port=22740):
    assert 1<=width<=8
    base=root/arm
    for name in ("native","logs","locks"):(base/name).mkdir(exist_ok=True)
    plan,tag,weight,lh=freeze(root,arm,seed);wh=sha(weight);torch.set_float32_matmul_precision("highest")
    camera=RegionalCamera(base,"v1c");actor=read_actor(weight);inp=base/"inputs";sys.path.insert(0,str(inp))
    from sim_client import Sim
    pool=ThreadPoolExecutor(width)
    def start(i):return Sim(port=port+i,server=str(inp/"server.py"),log=str(base/"logs"/f"physics_{i}.log"))
    envs=list(pool.map(start,range(width)))
    try:
        cases=[]
        for c in plan["cases"]:
            path=base/"native"/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{tag}.npz"
            if not path.exists():cases.append((c,path))
        for j in range(0,len(cases),width):
            pack=cases[j:j+width]
            def reset(v):
                i,(c,_)=v;return envs[i].fresh_reset(c["suite"],c["task"],c["init"])
            obs=list(pool.map(reset,enumerate(pack)))
            trials={i:observe_trial(envs[i],camera,actor,base,tag,c,x,lh,Controller,wh)for i,((c,_),x)in enumerate(zip(pack,obs))}
            frames={i:next(g) for i,g in trials.items()}
            while frames:
                ids=list(frames);z=camera.encode([frames[i]for i in ids]);cmd=[trials[i].send(x)for i,x in zip(ids,z)]
                results=list(pool.map(lambda ic:envs[ic[0]].step(ic[1]),zip(ids,cmd)))
                for i,o in zip(ids,results):
                    try: frames[i]=trials[i].send(o)
                    except StopIteration as complete:
                        data=complete.value;store(pack[i][1],data)
                        print(pack[i][1].stem,int(data["success"]),data["steps"],flush=True);del frames[i]
    finally:
        list(pool.map(lambda e:e.close(),envs));pool.shutdown()
    assert len(list((base/"native").glob("*_"+tag+".npz")))==80
    (base/"locks"/(tag+".complete")).write_text("80\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("operation",choices=("parity","native"));p.add_argument("root",type=Path);p.add_argument("arm",choices=ARMS);p.add_argument("--seed",type=int,choices=SEEDS);p.add_argument("--width",type=int,default=8);p.add_argument("--port",type=int,default=22740);a=p.parse_args()
    os.environ["INERTIA_V1C"]=str(a.root/"weights"/(a.arm+".pt"))
    if a.operation=="parity":register(a.root);parity(a.root,a.arm)
    else:assert a.seed is not None;run(a.root,a.arm,a.seed,a.width,a.port)
