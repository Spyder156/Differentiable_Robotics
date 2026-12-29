"""Blind native ACT deployment in a scene with one controlled, unannounced target displacement."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import numpy as np
import torch

from model import ActorPolicy
from native_dual import Sensor,calibration
from sim_client import Sim
from rollouts_next import trace_trial, stream_bytes, sha


def run(root,port,width):
    torch.set_float32_matmul_precision("highest");torch.set_num_threads(1)
    spec=json.loads((root/"stress_protocol.json").read_text())
    camera=Sensor(root,"ordered");calibration(root,"ordered",camera)
    alljobs=[(tag,c)for c in spec["cases"] for tag in spec["modes"]]
    done={tuple(x) for x in json.loads((root/"resume.json").read_text())}
    jobs=iter((tag,c)for tag,c in alljobs if (tag,c["id"]) not in done)
    actors={}
    for tag in spec["modes"]:
        p=root/"models"/(tag+".pt");wh=sha(p)
        fit=json.loads((root/"models"/(tag+".ready")).read_text());assert wh==fit["sha256"]
        ckpt=ActorPolicy.load(p).model
        seal=dict(tag=tag,training=fit,protocol=sha(root/"stress_protocol.json"),server=sha(root/"code/stress_server.py"),
                  execution=sha(Path(__file__)),canonical_trace=sha(root/"code/rollouts_next.py"),weight_sha256=wh,
                  sensor=sha(root/"outputs/ordered/sensor_parity.json"),actor_runtime=sha(root/"code/model.py"))
        blob=(json.dumps(seal,indent=2,sort_keys=True)+"\n").encode();stream_bytes(f"locks/{tag}.json",blob)
        actors[tag]=ckpt,wh,hashlib.sha256(blob).hexdigest()
    pool=ThreadPoolExecutor(width)
    def connect(i):
        return Sim(port=port+i,server=str(root/"code/stress_server.py"),log=str(root/"logs"/f"stress_{port+i}.log"))
    envs=list(pool.map(connect,range(width)))
    active={};frames={};identity={}
    try:
        while True:
            add=[]
            for i in range(width):
                if i not in active:
                    job=next(jobs,None)
                    if job:add.append((i,*job))
            def reset(x):
                i,tag,c=x;env=envs[i];obs=env.fresh_reset(c["suite"],c["task"],c["init"])
                env._send(dict(cmd="set_shift",dy=c["dy"]));assert env._recv() is True
                return obs
            for (i,tag,c),obs in zip(add,pool.map(reset,add)):
                actor,w,s=actors[tag];active[i]=trace_trial(envs[i],camera,actor,c,tag,w,obs,s)
                identity[i]=tag,c;frames[i]=next(active[i])
            if not active:break
            ids=sorted(active);f,w=camera.encode_pair([frames[i][0] for i in ids],[frames[i][1] for i in ids])
            actions=[active[i].send((a,b))for i,a,b in zip(ids,f,w)]
            observed=pool.map(lambda p:envs[p[0]].step(p[1]),zip(ids,actions))
            for i,obs in zip(ids,observed):
                try:frames[i]=active[i].send(obs)
                except StopIteration as end:
                    row=end.value;envs[i]._send(dict(cmd="shift_receipt"));receipt=envs[i]._recv()
                    if row["steps"]>=23:assert receipt is not None
                    row["shift_receipt"]=json.dumps(receipt,sort_keys=True)
                    tag,c=identity.pop(i);buf=io.BytesIO();np.savez_compressed(buf,**row)
                    name=f"trials/{tag}/{c['id']}.npz";stream_bytes(name,buf.getvalue());print(name,int(row["steps"]),file=sys.stderr,flush=True)
                    del active[i],frames[i]
    finally:
        list(pool.map(lambda e:e.close(),envs));pool.shutdown()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--port",type=int,default=27728);p.add_argument("--width",type=int,default=3)
    p.add_argument("--until",type=float);a=p.parse_args();run(a.root,a.port,a.width)
