"""Score regional cameras on actual native goals, retaining the exact consumed EMA and raw trace."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,json,os,sys
import numpy as np
import torch
from compare import ALPHA,protocol
from native import Controller,atomic_json,observe_trial,read_actor
from sensor import RegionalCamera
from register import sha
from vector import store


class EMAController(Controller):
    def __init__(self,actor,language):super().__init__(actor,language);self.state=None;self.consumed=[]
    def step(self,z,q,t):
        x=z.astype("f");self.state=x.copy()if self.state is None else ALPHA*x+(1-ALPHA)*self.state
        consumed=self.state.astype("f2");self.consumed.append(consumed);return super().step(consumed,q,t)
    def measurements(self):return dict(visual_consumed=np.stack(self.consumed))


def freeze(root,kind,seed):
    spec=protocol(root);tag=f"{kind}_{seed}";weight=root/"models"/(tag+".pt");receipt=json.loads(weight.with_suffix(".json").read_text())
    assert receipt["weights"]==sha(weight)and receipt["protocol"]==sha(root/"protocol.json")
    for other in spec["modes"]:
        p=root/"models"/f"{other}_{seed}.json"
        if p.exists():
            ob=json.loads(p.read_text());assert all(ob[k]==receipt[k]for k in ("initial_parameters","batch_schedule","params","steps","source_ticks"))
    lock=root/"locks"/(tag+".json");sig=dict(tag=tag,seed=seed,weights={tag:sha(weight)},protocol=sha(root/"protocol.json"),camera_parity=sha(root/"camera_parity.json"),
       recorder=sha(root/"inputs/native_probe.py"),server=sha(root/"inputs/sim_server.py"),wrapper=sha(root/"inputs/server.py"),device=torch.cuda.get_device_name(),same_parameters=receipt["initial_parameters"],same_batches=receipt["batch_schedule"])
    if lock.exists():assert json.loads(lock.read_text())==sig
    else:atomic_json(lock,sig)
    return spec,lock,tag,weight,sig


@torch.inference_mode()
def run(root,kind,seed,width,port):
    spec,lock,tag,path,sig=freeze(root,kind,seed);lockhash=sha(lock);weight=sig["weights"][tag]
    torch.set_float32_matmul_precision("highest");actor=read_actor(path);cam=RegionalCamera(root,kind);factory=EMAController if kind=="ema"else Controller
    sys.path.insert(0,str(root/"inputs"));from sim_client import Sim
    pool=ThreadPoolExecutor(width)
    def new(i):return Sim(port=port+i,server=str(root/"inputs/server.py"),log=str(root/"logs"/f"physics_{i}.log"))
    envs=list(pool.map(new,range(width)))
    try:
        tasks=[]
        for c in spec["cases"]:
            out=root/"native"/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{tag}.npz"
            if not out.exists():tasks.append((c,out))
        for j in range(0,len(tasks),width):
            batch=tasks[j:j+width]
            def reset(it):
                i,(c,_)=it;return envs[i].fresh_reset(c["suite"],c["task"],c["init"])
            obs=list(pool.map(reset,enumerate(batch)))
            trials={i:observe_trial(envs[i],cam,actor,root,tag,c,x,lockhash,factory,weight)for i,((c,_),x)in enumerate(zip(batch,obs))}
            frames={i:next(g)for i,g in trials.items()}
            while frames:
                ids=list(frames);rows=cam.encode([frames[i]for i in ids]);cmd=[trials[i].send(z)for i,z in zip(ids,rows)]
                rv=list(pool.map(lambda a:envs[a[0]].step(a[1]),zip(ids,cmd)))
                for i,ob in zip(ids,rv):
                    try:frames[i]=trials[i].send(ob)
                    except StopIteration as done:
                        data=done.value;store(batch[i][1],data);print(batch[i][1].stem,data["steps"],int(data["success"]),flush=True);del frames[i]
    finally:list(pool.map(lambda e:e.close(),envs));pool.shutdown()
    (root/"locks"/(tag+".complete")).write_text("complete\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("kind");p.add_argument("seed",type=int);p.add_argument("--width",type=int,default=8);p.add_argument("--port",type=int,default=22680);a=p.parse_args();run(a.root,a.kind,a.seed,a.width,a.port)
