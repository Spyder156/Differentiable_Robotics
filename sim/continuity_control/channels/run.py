"""Run the identical frozen ACT's two camera proposals on each policy's current state."""
from collections import deque
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import torch


@torch.inference_mode()
def run(args):
    root = args.root
    sys.path.insert(0, str(root / "code"))
    from runner import Motor, checksum, digest, emit, key
    sys.path.insert(0, str(root / "inputs"))
    from sim_client import Sim
    study = root / "channels"
    protocol = json.loads((study / "protocol.json").read_text())
    for name, hashed in protocol["source"].items():
        assert checksum(study / "code" / name) == hashed
    motor = Motor(root, args.assets)
    env = Sim(port=args.port, server=str(study / "code/server.py"), log=str(study / f"sim_{args.port}.log"))
    cases = protocol["cases"] if not args.sentinel else [dict(suite="spatial", task=0, init=10, seed=11)]
    conditions = protocol["conditions"] if not args.sentinel else ("ema_ema", "raw_raw")
    skip = set(args.skip.split(","))
    try:
        for idx, case in enumerate(cases):
            if idx % 2 != args.lane:
                continue
            cache, reference = {}, None
            for condition in conditions:
                name = key(case) + "_" + condition
                if name in skip:
                    continue
                ob = env.fresh_reset(case["suite"],case["task"],case["init"])
                start = [env.fingerprint(), digest(ob["img"]), digest(ob["wrist"]), digest(ob["state"])]
                if reference is None:
                    reference = start
                assert start == reference
                task = motor.assets.task_id(ob["task"])
                actor = motor.actors[case["seed"],"smooth"]
                histories = {"raw":deque(maxlen=6), "ema":deque(maxlen=6)}
                arm, jaw = condition.split("_")
                previous = np.zeros(7, dtype="float32")
                ema = None
                rec = {k:[] for k in ("q","a","raw_plan","ema_plan","ticks","img","rgb","frames")}
                for tick in range(ob["max_steps"]):
                    raw = motor.feature(ob["img"],cache)
                    ema = raw if ema is None else .25*raw + .75*ema
                    for stream, camera in (("ema",ema),("raw",raw)):
                        proposal = motor.command(actor,camera.half().float(),ob["state"],previous,task,histories[stream],tick)
                        if proposal is not None:
                            rec[stream+"_plan"].append(proposal[:10].copy())
                    if tick%10 == 0:
                        rec["ticks"].append(tick)
                    a = rec[arm+"_plan"][-1][tick%10].copy()
                    a[6] = rec[jaw+"_plan"][-1][tick%10,6]
                    rec["a"].append(a);rec["q"].append(ob["state"].copy());rec["img"].append(digest(ob["img"]))
                    if tick%8==0:
                        rec["rgb"].append(ob["img"][::2,::2].copy());rec["frames"].append(tick)
                    previous=a
                    received=env.step(a);ob.update(received)
                    if received["done"]:
                        break
                rec["rgb"].append(ob["img"][::2,::2].copy());rec["frames"].append(tick+1)
                env._send({"cmd":"end_metrics"})
                metrics=env._recv()
                physical={k:np.asarray(v,dtype=np.float32 if k in ("pad","center","pos","rise") else bool)for k,v in metrics["fields"].items()}
                assert all(len(v)==tick+2 for v in physical.values())
                emit(name,dict(**case,**rec,**physical,condition=condition,task_name=ob["task"],steps=tick+1,success=bool(ob["success"]),
                               end_q=ob["state"].copy(),end_img=digest(ob["img"]),start=start,end=env.fingerprint(),
                               goals=json.dumps(metrics["goals"]),objects=np.asarray(metrics["objects"],dtype=str),terminals=np.asarray(metrics["terminals"],int),
                               receivers=np.asarray(metrics["receivers"],int),fixtures=np.asarray(metrics["fixtures"],dtype=str),
                               protocol=checksum(study/"protocol.json")))
    finally:
        env.close()

if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("assets",type=Path)
    p.add_argument("--port",type=int,required=True);p.add_argument("--lane",type=int,default=0)
    p.add_argument("--sentinel",action="store_true");p.add_argument("--skip",default="")
    run(p.parse_args())
