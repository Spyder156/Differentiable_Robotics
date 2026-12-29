"""Execute the remaining 32 capable-motor tasks on the released stress simulator lanes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

from model import ActorPolicy
from native import read_actor
from native_dual import Sensor,calibration
from sim_client import Sim
from rollouts_next import trace_trial,stream_bytes,sha


def run(root,port,width,until):
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    cases=json.loads((root/"protocol.json").read_text())["cases"][8:40]
    tags=("strong_fixed_11","strong_direct_11","strong_turn_11")
    done={tuple(p)for p in json.loads((root/"resume.json").read_text())}
    jobs=iter((m,c)for c in cases for m in tags if (m,c["id"]) not in done)
    sensor=Sensor(root,"ordered");calibration(root,"ordered",sensor)
    motor_path=root/"strong_actor.pt";motor_sha=sha(motor_path)
    assert motor_sha=="e701e23483b71a3fb4fd3f22573c975c80079618b35b8d539b2993f09b0e1c80"
    motor=read_actor(motor_path)
    actors={}
    for tag in tags:
        p=root/"models"/(tag.removeprefix("strong_")+".pt")
        fit=json.loads(p.with_suffix(".ready").read_text());w=sha(p);assert w==fit["sha256"]
        ck=ActorPolicy.load(p).model
        rec=dict(training=fit,gate_sha256=w,capable_motor=motor_sha,sensor=sha(root/"outputs/ordered/sensor_parity.json"),
                 protocol=sha(root/"protocol.json"),continuation=sha(root/"continuation.json"),
                 trace_runtime=sha(root/"code/rollouts_next.py"),actor_runtime=sha(root/"code/model.py"),
                 transfer_runtime=sha(root/"code/capable.py"),scheduler=sha(Path(__file__)),
                 ownership="Only same-device first-layout original roster positions 8..39. First eight positions are owned by the original cohort.")
        b=(json.dumps(rec,sort_keys=True,indent=2)+"\n").encode();stream_bytes(f"locks_strong/{tag}.json",b)
        actors[tag]=(ck,motor),w,hashlib.sha256(b).hexdigest()
    pool=ThreadPoolExecutor(width)
    envs=list(pool.map(lambda i:Sim(port=port+i,server=str(root/"inputs/server.py"),log=str(root/"logs"/f"strong_{port+i}.log")),range(width)))
    active={};frames={};identity={}
    try:
        while True:
            new=[]
            if time.time()<until:
                for i in range(width):
                    if i not in active:
                        job=next(jobs,None)
                        if job:new.append((i,*job))
            def reset(row):
                i,tag,c=row;return envs[i].fresh_reset(c["suite"],c["task"],c["init"])
            for (i,tag,c),obs in zip(new,pool.map(reset,new)):
                actor,w,s=actors[tag];active[i]=trace_trial(envs[i],sensor,actor,c,tag,w,obs,s)
                identity[i]=tag,c;frames[i]=next(active[i])
            if not active:break
            ids=sorted(active);f,w=sensor.encode_pair([frames[i][0]for i in ids],[frames[i][1]for i in ids])
            actions=[active[i].send((a,b))for i,a,b in zip(ids,f,w)]
            for i,obs in zip(ids,pool.map(lambda item:envs[item[0]].step(item[1]),zip(ids,actions))):
                try:frames[i]=active[i].send(obs)
                except StopIteration as result:
                    row=result.value;tag,c=identity.pop(i);buf=io.BytesIO();np.savez_compressed(buf,**row)
                    name=f"trials/{tag}/{c['id']}.npz";stream_bytes(name,buf.getvalue());print(name,row["steps"],file=sys.stderr,flush=True)
                    del active[i],frames[i]
    finally:
        list(pool.map(lambda env:env.close(),envs));pool.shutdown()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--port",type=int,required=True)
    p.add_argument("--width",type=int,required=True);p.add_argument("--until",type=float,required=True)
    a=p.parse_args();run(a.root,a.port,a.width,a.until)
