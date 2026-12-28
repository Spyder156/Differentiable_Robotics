"""Batch camera measurements across independent physical starts; carry every episode to completion."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse, json, os, sys
import numpy as np
import torch
from native import Camera,observe_trial,read_actor,sha


def store(path,data):
    tmp=path.with_suffix(".part")
    with tmp.open("wb") as stream:np.savez_compressed(stream,**data)
    tmp.replace(path)


@torch.inference_mode()
def run(root,phase,width,port):
    lock=root/"locks"/(phase+".json");frozen=json.loads(lock.read_text())
    for f,digest in frozen["code"].items():assert digest==sha(root/"code"/f)
    spec=json.loads((root/"protocol.json").read_text());cam=Camera(root/"inputs",Path(os.environ["INERTIA_V1C"]))
    sys.path.insert(0,str(root/"inputs"));from sim_client import Sim
    pool=ThreadPoolExecutor(width)
    def new(i):return Sim(port=port+i,server=str(root/"inputs/server.py"),log=str(root/"logs"/f"physics_{i}.log"))
    envs=list(pool.map(new,range(width)));lockhash=sha(lock)
    try:
        for tag,expected in frozen["weights"].items():
            path=root/"models"/(tag+".pt");assert sha(path)==expected
            actor=read_actor(path);pending=[]
            for c in spec["cases"]:
                name=f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{tag}"
                dest=root/"native"/(name+".npz")
                if not dest.exists():pending.append((c,dest))
            def reset(item):
                e,c=item;return e.fresh_reset(c["suite"],c["task"],c["init"])
            for first in range(0,len(pending),width):
                jobs=pending[first:first+width];observations=list(pool.map(reset,zip(envs,(c for c,_ in jobs))))
                sessions={i:observe_trial(envs[i],cam,actor,root,tag,c,obs,lockhash) for i,((c,_),obs) in enumerate(zip(jobs,observations))}
                frames={i:next(g)for i,g in sessions.items()}
                while frames:
                    ids=list(frames);features=cam.encode([frames[i] for i in ids])
                    actions=[sessions[i].send(f) for i,f in zip(ids,features)]
                    results=list(pool.map(lambda pair:envs[pair[0]].step(pair[1]),zip(ids,actions)))
                    for i,obs in zip(ids,results):
                        try:frames[i]=sessions[i].send(obs)
                        except StopIteration as end:
                            data=end.value;dest=jobs[i][1];store(dest,data)
                            print(dest.stem,data["steps"],int(data["success"]),flush=True);del frames[i]
    finally:
        list(pool.map(lambda env:env.close(),envs));pool.shutdown()
    (root/"locks"/(phase+".complete")).write_text("complete\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("phase");p.add_argument("--width",type=int,default=8);p.add_argument("--port",type=int,default=22550);a=p.parse_args();assert 1<=a.width<=8
    run(a.root,a.phase,a.width,a.port)
