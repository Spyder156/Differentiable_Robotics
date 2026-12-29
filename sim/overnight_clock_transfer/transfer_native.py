"""Deploy clocks on different task identities using the same unmodified ACT motor."""
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from native import Camera,Controller,observe_trial,read_actor
from vector import store
from transfer_design import BASE,SEEDS,RULES,atomic,register,sha
from transfer_fit import FrozenClock


def uniform(seed,c,block,phase):
    name=f"heldout-clock/{seed}/{c['suite']}/{c['task']}/{c['init']}/{block}/{phase}"
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],"little")/2**64


class ClockControl(Controller):
    def __init__(self,actor,language,case,seed,rule,clock,ck):
        super().__init__(actor,language)
        self.case=case;self.seed=seed;self.rule=rule;self.clock=clock;self.ck=ck
        self.times=[];self.scores=[];self.angles=[];self.draws=[];self.choices=[];self.used=False

    @torch.inference_mode()
    def step(self,z,q,t):
        self.hist.append((z.copy(),q.copy(),self.previous.copy(),t))
        phase=t%20;launch=phase==0;mem=None
        if launch:self.used=False
        if phase in (6,10,14) and not self.used:
            u=uniform(self.seed,self.case,t//20,phase);angle=0.
            if self.rule=="fixed":p=float(phase==10)
            elif phase==14:p=1.
            elif self.rule.endswith("_draw"):
                m=self.ck["mass"];p=m[0] if phase==6 else m[1]/max(1e-7,1-m[0])
            else:
                a,b,c,steps,lang=self.batch();held=torch.tensor(self.plan[phase:phase+10],device="cuda")[None]
                prob,bend=self.clock.hazard(a[:,-8:],b[:,-8:],c[:,-8:],steps[:,-8:].float()*.05,lang,held,int(phase==10),self.ck["stats"])
                p=float(prob);angle=float(bend)
            launch=u<p;self.used=launch
            self.times.append(t);self.scores.append(p);self.angles.append(angle);self.choices.append(launch);self.draws.append(u)
        if launch:
            with torch.autocast("cuda",dtype=torch.bfloat16):
                mem=self.actor.mix(*self.batch());raw=self.actor.plan(mem)[0].float()
            self.plan=self.actor.native(raw)[0].cpu().numpy();self.age=0
        cmd=self.plan[self.age].copy();self.age+=1;self.previous=cmd
        return cmd,mem

    def measurements(self):
        return dict(boundary_ticks=self.times,boundary_hazard=self.scores,turn=self.angles,selected=self.choices,uniform_draw=self.draws)


def run(root):
    spec=register(root);sys.path.insert(0,str(BASE/"inputs"))
    from sim_client import Sim
    torch.set_num_threads(2);torch.set_float32_matmul_precision("highest")
    cam=Camera(BASE/"inputs",Path(os.environ["INERTIA_V1C"]))
    width=8;pool=ThreadPoolExecutor(width);(root/"logs").mkdir(exist_ok=True)
    def start(i):return Sim(port=23010+i,server=str(BASE/"inputs/server.py"),log=str(root/"logs"/f"physics_{i}.log"))
    envs=list(pool.map(start,range(width)))
    try:
        for seed in SEEDS:
            motorpath=BASE/"strong_source"/f"bidi_{seed}.pt";actor=read_actor(motorpath);mh=sha(motorpath)
            assert mh==spec["motor_weights"][str(seed)]
            for fold in (0,1):
                for rule in RULES:
                    ck=clock=None
                    if rule!="fixed":
                        kind=rule.split("_")[0];p=root/"models"/f"{kind}_{fold}_{seed}.pt";lock=p.with_suffix(".json")
                        meta=json.loads(lock.read_text());assert sha(p)==meta["weight"] and meta["motor"]==mh
                        lh=sha(lock);ck=torch.load(p,weights_only=True,map_location="cuda");clock=FrozenClock(kind).cuda().eval();clock.load_state_dict(ck["state"])
                    else:lh=sha(root/"protocol.json")
                    folder=root/"native"/f"{rule}_{fold}_{seed}";folder.mkdir(exist_ok=True,parents=True)
                    jobs=[]
                    for item in spec["cases"]:
                        if item["fold"]!=fold:continue
                        c={k:item[k] for k in ("suite","task","init")};c["clock_fold"]=fold
                        target=folder/f"{c['suite']}_t{c['task']:02}_i{c['init']:02}.npz"
                        if not target.exists():jobs.append((c,target))
                    for j in range(0,len(jobs),width):
                        pack=jobs[j:j+width]
                        def reset(it):
                            i,(c,_)=it;return envs[i].fresh_reset(c["suite"],c["task"],c["init"])
                        observations=list(pool.map(reset,enumerate(pack)))
                        trials={i:observe_trial(envs[i],cam,actor,root,rule,c,ob,lh,
                            lambda a,l,c=c:ClockControl(a,l,c,seed,rule,clock,ck),mh)
                            for i,((c,_),ob) in enumerate(zip(pack,observations))}
                        frames={i:next(v) for i,v in trials.items()}
                        while frames:
                            ids=list(frames);v=cam.encode([frames[i] for i in ids])
                            cmd=[trials[i].send(z) for i,z in zip(ids,v)]
                            res=list(pool.map(lambda pair:envs[pair[0]].step(pair[1]),zip(ids,cmd)))
                            for i,ob in zip(ids,res):
                                try:frames[i]=trials[i].send(ob)
                                except StopIteration as end:
                                    data=end.value;store(pack[i][1],data);del frames[i]
                                    print(folder.name,pack[i][1].stem,data["steps"],int(data["success"]),flush=True)
                    assert len(list(folder.glob("*.npz")))==30
    finally:
        list(pool.map(lambda e:e.close(),envs));pool.shutdown()
    (root/"native.complete").write_text("900 outcomes under clocks withheld from these instructions.\n")


if __name__=="__main__":run(Path(sys.argv[1]))
