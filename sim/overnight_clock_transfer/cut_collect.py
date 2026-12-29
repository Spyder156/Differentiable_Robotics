"""Execute both physical continuations with one change to the timing of one proposal."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from native import Camera,Controller,observe_trial,read_actor
from vector import store
from transfer_design import sha
from cut_register import register


class SingleCut(Controller):
    def __init__(self, actor, lang, block, early):
        super().__init__(actor,lang)
        self.block = block
        self.early = early
        self.until = {}

    @torch.inference_mode()
    def step(self,z,q,t):
        self.hist.append((z.copy(),q.copy(),self.previous.copy(),t))
        launch = t%10==0
        if t == self.block+6:
            v,qhist,prev,steps,_ = self.batch()
            self.until = {"decision_z":v[0,-8:].half().cpu().numpy(),"decision_q":qhist[0,-8:].cpu().numpy(),
                          "decision_previous":prev[0,-8:].cpu().numpy(),"decision_t":steps[0,-8:].cpu().numpy(),
                          "decision_plan":self.plan[6:16].copy()}
            launch = self.early
        if t == self.block+10 and self.early:
            launch = False
        memory = None
        if launch:
            with torch.autocast("cuda",dtype=torch.bfloat16):
                memory=self.actor.mix(*self.batch())
                pred=self.actor.plan(memory)[0].float()
            self.plan=self.actor.native(pred)[0].cpu().numpy()
            self.age=0
        cmd=self.plan[self.age].copy()
        self.age+=1
        self.previous=cmd
        return cmd,memory

    def measurements(self):
        return self.until


@torch.inference_mode()
def run(root):
    from sim_client import Sim
    spec=register(root)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    camera=Camera(root/"inputs", root/"inputs/camera.pt")
    actor=read_actor(root/"inputs/bidi_11.pt")
    lock=sha(root/"protocol.json")
    width=6
    pool=ThreadPoolExecutor(width)
    def make(i):
        return Sim(port=23170+i,server=str(root/"inputs/server.py"),log=str(root/"logs"/f"physical_{i}.log"))
    envs=list(pool.map(make,range(width)))
    try:
        for policy in ("late","early"):
            folder=root/"native"/policy
            folder.mkdir(parents=True,exist_ok=True)
            jobs=[]
            for item in spec["cases"]:
                c={k:item[k] for k in ("suite","task","init","block","fold","validation")}
                dst=folder/f"{c['suite']}_t{c['task']:02}_i{c['init']:02}.npz"
                if not dst.exists():
                    jobs.append((c,dst))
            for offset in range(0,len(jobs),width):
                batch=jobs[offset:offset+width]
                def reset(pair):
                    i,(c,_)=pair
                    return envs[i].fresh_reset(c["suite"],c["task"],c["init"])
                observations=list(pool.map(reset,enumerate(batch)))
                trials={}
                for i,((c,_),observation) in enumerate(zip(batch,observations)):
                    assert camera.ids[camera.clean(observation["task"])] == next(x["task_index"] for x in spec["cases"] if x["suite"]==c["suite"] and x["task"]==c["task"])
                    def control(a,g,b=c["block"]):
                        return SingleCut(a,g,b,policy=="early")
                    trials[i]=observe_trial(envs[i],camera,actor,root,policy,c,observation,lock,control,spec["motor"])
                frames={i:next(trial) for i,trial in trials.items()}
                while frames:
                    ids=list(frames)
                    z=camera.encode([frames[i] for i in ids])
                    cmd=[trials[i].send(v) for i,v in zip(ids,z)]
                    res=list(pool.map(lambda p:envs[p[0]].step(p[1]),zip(ids,cmd)))
                    for i,ob in zip(ids,res):
                        try:
                            frames[i]=trials[i].send(ob)
                        except StopIteration as done:
                            store(batch[i][1],done.value)
                            print(policy,batch[i][1].stem,int(done.value["success"]),flush=True)
                            del frames[i]
            assert len(list(folder.glob("*.npz")))==240
    finally:
        list(pool.map(lambda env:env.close(),envs))
        pool.shutdown()
    (root/"native.complete").write_text("240 matched pairs, 480 complete native episodes.\n")


if __name__=="__main__":
    run(Path(sys.argv[1]))
