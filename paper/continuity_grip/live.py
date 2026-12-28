"""Native prospective ACT comparison. Hidden telemetry is inaccessible until the end_metrics call."""
import argparse,hashlib,json,os,sys,time
from collections import deque
from pathlib import Path
import numpy as np
import torch
BASE=Path("/workspace/aktok/dec29_path_actor")
ROOT=Path("/tmp/continuity_grip")
sys.path.insert(0,str(BASE/"code"))
from study import H,image,words
from policy import Actor
from straight_runtime import VisualStream
from sim_client import Sim
from native_anchor import AnchorAssets


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(path,value):
    p=path.with_suffix(".part");p.write_text(json.dumps(value,indent=2)+"\n");p.replace(path)


def history(seq):
    return torch.stack([seq[0]]*(H-len(seq))+list(seq),1)


@torch.inference_mode()
def trial(sim,asset,vis,proj,actor,goal,head,case,mode,lock):
    obs=sim.fresh_reset(case["suite"],case["task"],case["init"]);start=sim.fingerprint()
    assert asset._clean(obs["task"])==asset._clean(case["instruction"])
    camera=hashlib.sha256(obs["img"].tobytes()+obs["state"].tobytes()).hexdigest()
    if head is not None:head.reset()
    prev=torch.zeros(1,7,device="cuda")
    hs=deque(maxlen=H);qlog=[];us=[];nom=[];rgb=[];ticks=[];calls=[]
    for t in range(int(obs["max_steps"])):
        im=obs["img"];q=torch.as_tensor(obs["state"],device="cuda")[None]
        z=vis(proj.from_raw(asset.vision_batch([im]))).half().float()[:,None]
        sensor=actor.observe(z,q[:,None],prev[:,None],goal)[:,0].float();hs.append(sensor)
        age=t%10
        if age==0:
            with torch.autocast("cuda",dtype=torch.bfloat16):
                seq,_,_=actor.plan(history(hs))
            seq=seq.float();calls.append(t)
        nominal=actor.native(seq[:,age])[0].detach()
        u=nominal.clone()
        if head is not None:
            value=float(head.step(sensor[0],q[0],prev[0],nominal,age))
            if value not in (-1.,1.):raise ValueError(("nonbinary head output",value))
            u[6]=value
        assert torch.equal(u[:6],nominal[:6])
        qlog.append(obs["state"]);us.append(u.cpu().numpy());nom.append(nominal.cpu().numpy())
        if t%16==0:rgb.append(im[::2,::2].copy());ticks.append(t)
        obs=sim.step(us[-1]);prev=u[None]
        if obs["success"]:break
    rgb.append(obs["img"][::2,::2].copy());ticks.append(t+1)
    sim._send({"cmd":"end_metrics"});gt=sim._recv()
    p=ROOT/"outbox"/f'{case["suite"]}_{case["task"]}_{case["init"]}_{mode}.npz'
    v={k:x.astype(np.float32) if k in ("pad","center","pos","rise") else x.astype(bool) for k,x in gt["fields"].items()}
    assert len(v["clauses"])==len(us)+1 and bool(v["clauses"][-1].all())==bool(obs["success"])
    tmp=p.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**v,suite=case["suite"],task=case["task"],init=case["init"],instruction=case["instruction"],group=case["group"],mode=mode,seed=11,
            initial=start,camera=camera,goal=bool(obs["success"]),steps=len(us),calls=calls,q=np.asarray(qlog),applied=np.asarray(us),nominal=np.asarray(nom),
            objects=np.array(gt["objects"]),terminals=np.array(gt["terminals"],int),fixtures=np.array(gt["fixtures"]),receivers=np.array(gt["receivers"],int),
            goals=json.dumps(gt["goals"]),frames=ticks,rgb=rgb,lock=lock)
    tmp.replace(p);write_json(ROOT/"receipts"/(p.stem+".json"),dict(file=p.name,sha256=sha(p),size=p.stat().st_size))
    print(p.name,len(us),int(obs["success"]),flush=True)


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    proto=json.loads((ROOT/"protocol.json").read_text())
    # The exact transferred source checkpoint and loader for each arm are also hashed here.
    paths=[ROOT/"protocol.json",ROOT/"input/predictive_11.pt",ROOT/"code/live.py",ROOT/"code/server.py",ROOT/"code/grip_head.py",ROOT/"code/native_probe.py",
           ROOT/"input/bce.pt",ROOT/"input/event.pt",ROOT/"input/new_words.json",ROOT/"input/new_language.npz",BASE/"inputs/predictive.pt",
           BASE/"inputs/projections.npz",BASE/"inputs/text_clip.npz",BASE/"code/policy.py",BASE/"code/study.py",BASE/"code/straight_runtime.py",BASE/"code/straight_model.py",
           Path("/workspace/aktok/multichunk/code/native_anchor.py"),Path("/tmp/continuity_acquisition/sim_server.py")]
    spec={str(p):sha(p) for p in paths}
    if spec[str(ROOT/"input/predictive_11.pt")]!=proto["prior_sha256"]:raise ValueError("parent ACT checkpoint changed")
    lockfile=ROOT/"native_lock.json"
    if lockfile.exists():assert json.loads(lockfile.read_text())==spec
    else:write_json(lockfile,spec)
    key=sha(lockfile)
    sys.path.insert(0,str(ROOT/"code"))
    from grip_head import DeployedGrip
    heads={"parent":None,"bce":DeployedGrip(ROOT/"input/bce.pt",device="cuda"),"event":DeployedGrip(ROOT/"input/event.pt",device="cuda")}
    actor=Actor().cuda().eval();actor.load_state_dict(torch.load(ROOT/"input/predictive_11.pt",weights_only=True))
    asset=AnchorAssets();vis=image();proj=VisualStream(None,BASE/"inputs/projections.npz","cuda");txt=words()
    nn=json.loads((ROOT/"input/new_words.json").read_text())
    with np.load(ROOT/"input/new_language.npz") as d:external=torch.tensor((d["tokens"]*d["mask"][...,None]).sum(1)/d["mask"].sum(1)[:,None],device="cuda",dtype=torch.float32)
    sim=Sim(port=22518,server=str(ROOT/"code/server.py"),log=str(ROOT/"logs/sim.log"))
    try:
        for case in proto["cohort"]:
            if case["suite"]=="90":
                j=next(i for i,n in enumerate(nn) if n["task"]==case["task"]);goal=external[j:j+1]
            else:
                j=asset.task_id(case["instruction"]);goal=txt[j:j+1]
            for mode in proto["variants"]:
                tag=f'{case["suite"]}_{case["task"]}_{case["init"]}_{mode}'
                if (ROOT/"receipts"/(tag+".json")).exists():continue
                trial(sim,asset,vis,proj,actor,goal,heads[mode],case,mode,key)
    finally:sim.close()
    (ROOT/"COMPLETE").write_text(str(time.time()))


if __name__=="__main__":
    main()
