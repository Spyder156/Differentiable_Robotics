"""Deploy one ACT with three ways of executing the exact same kind of motor plan."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from feedback import command, predictors, sample_path

ROOT=Path(os.environ["RECOVERY_INTEGRATION"])
sys.path.insert(0,str(ROOT/"study"))
from driver import Camera, Controller, Engine, HORIZON, photo, read_actor, save


def episode(row, mode, cam, actor, calibration):
    obs=yield "native",dict(cmd="reset",row=row)
    lang=cam.language[cam.ids[cam.clean(obs["instruction"])]]
    controller=Controller(actor,lang)
    initial=obs["initial"]
    target=int(obs["target"])
    previous=np.zeros(7,np.float32)
    last_q=obs["q"].copy()
    trace={k:[] for k in ("q","a","nominal","launch","proposal","xyz_path","expected_motion",
                          "frames","rgb","wrist","grasp","rise","error","phys","hash_front")}
    beta=np.array(calibration["beta"])
    for t in range(HORIZON[row["meta"]["suite"]]+1):
        q=obs["q"]
        trace["q"].append(q.copy())
        trace["phys"].append(obs["physics"])
        trace["hash_front"].append(hashlib.sha256(np.ascontiguousarray(obs["img"]).tobytes()).hexdigest())
        trace["grasp"].append(bool(obs["grasp"][target]))
        trace["rise"].append(float(obs["rise"][target]))
        end=obs["done"] or t==HORIZON[row["meta"]["suite"]]
        if t%8==0 or end:
            trace["rgb"].append(photo(obs["img"])[::2,::2].copy())
            trace["wrist"].append(photo(obs["wrist"])[::2,::2].copy())
            trace["frames"].append(t)
        if end:break
        z=yield "encode",obs["img"]
        controller.hist.append((z.copy(),q.copy(),previous.copy(),t))
        age=t%10
        if age==0:
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                memory=actor.mix(*controller.batch())
                act,pose,_=actor.plan(memory)
            plan=actor.native(act.float())[0].cpu().numpy()
            xyz=(pose.float()*actor.qs)[0,:,:3].cpu().numpy()
            path=calibration["scale"]*sample_path(xyz-xyz[:1],calibration["phase"])
            expect=predictors(plan[:10,:3],q[:3]-last_q[:3])@beta
            origin=q[:3].copy()
            trace["launch"].append(t);trace["proposal"].append(plan)
            trace["xyz_path"].append(path);trace["expected_motion"].append(expect)
        observed=q[:3]-origin
        u=command(mode,plan[age],path[age],expect[age],observed)
        if age==0:
            assert np.array_equal(u,plan[0])
        assert np.array_equal(u[3:],plan[age,3:])
        trace["nominal"].append(plan[age].copy());trace["error"].append(path[age]-observed)
        last_q=q.copy()
        obs=yield "native",dict(cmd="step",a=u.tolist())
        assert np.array_equal(obs["applied"],u)
        previous=u
        trace["a"].append(u)
    save("rollouts/"+row["id"]+"_"+mode+".npz",dict(id=row["id"],mode=mode,task=row["task_name"],
         physical_condition=row["mode"],init=row["init"],success=bool(obs["done"]),steps=t,initial=initial,**trace))


def main(work,width):
    cfg=json.loads((work/"protocol.json").read_text())
    cal=json.loads((work/"calibration.json").read_text())
    weight=ROOT/"bidi_11.pt"
    assert hashlib.sha256(weight.read_bytes()).hexdigest()==cfg["checkpoint"]
    cam=Camera(ROOT/"inputs",Path(os.environ["INERTIA_V1C"]))
    actor=read_actor(weight)
    done=set((work/"completed.txt").read_text().splitlines()) if (work/"completed.txt").exists() else set()
    pairs=[(r,m) for r in sorted(cfg["rows"],key=lambda r:hashlib.sha256(r["id"].encode()).hexdigest()) for m in cfg["methods"]
           if r["id"]+"_"+m not in done]
    queue=iter(pairs)
    workers=[Engine(50+i) for i in range(width)]
    active={}
    try:
        for w in workers:w.connect()
        def new(i):
            item=next(queue,None)
            if item is None:active.pop(i,None);return
            row,mode=item
            gen=episode(row,mode,cam,actor,cal)
            active[i]=(gen,next(gen))
        for i in range(width):new(i)
        while active:
            sims=[i for i,(_,v) in active.items() if v[0]=="native"]
            enc=[i for i,(_,v) in active.items() if v[0]=="encode"]
            for i in sims:workers[i].conn.send(active[i][1][1])
            values={}
            if enc:values.update(zip(enc,cam.encode([active[i][1][1]for i in enc])))
            for i in sims:values[i]=workers[i].conn.recv()
            for i,value in values.items():
                gen=active[i][0]
                try:active[i]=(gen,gen.send(value))
                except StopIteration:new(i)
    finally:
        for worker in workers:worker.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("--width",type=int,default=2)
    args=p.parse_args()
    main(args.work,args.width)
