"""Exchange the visual encoder and ACT once the same source policy has physically lifted its target."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from canonical_batch import CanonicalBF16
from design import ARMS, SEEDS, sealed, sha
from native import Controller, observe_trial, read_actor
from vector import store


def register(root):
    home=root/"lift_fork"
    for name in ("native","logs"):
        (home/name).mkdir(parents=True,exist_ok=True)
    spec=json.loads((root/"motor_protocol.json").read_text())
    cases=[c for c in spec["cases"] if c["exposure"]=="familiar" and c["init"]==31]
    assert len(cases)==30 and len({(c["suite"],c["task"])for c in cases})==30
    protocol=home/"protocol.json"
    if protocol.is_file():
        old=json.loads(protocol.read_text())
        assert old["program"]==sha(Path(__file__)) and old["parent"]==sha(root/"motor_protocol.json")
        return old
    assert not list((home/"native").glob("*.npz"))
    jobs=[]
    for source in ARMS:
        for seed in SEEDS:
            for c in cases:
                tag=f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{source}_{seed}"
                p=root/source/"native"/(tag+".npz")
                with np.load(p) as f:
                    terms=f["terminals"]; n=int(f["steps"])
                    lifted=(f["grasp"][:,terms] & (f["rise"][:,terms]>=.025)).any(1)
                    first=np.flatnonzero(lifted)
                    t=int(first[0]) if first.size else None
                    fork=((t+9)//10)*10 if t is not None else None
                    if fork is not None and fork>=n:fork=None
                jobs.append(dict(**c,tag=tag,source=source,seed=seed,reference=sha(p),first_lift=t,
                    trigger=fork,placebo=bool(c["task"]==0 and seed==11)))
    data=dict(program=sha(Path(__file__)),parent=sha(root/"motor_protocol.json"),source_batch=sha(root/"source_batch_protocol.json"),
        target="Compare the original native continuation with an exchange for the other encoder and paired motor after exactly the same realized physical lift. First eligible fixed-ten motor query at or after first named bilateral 25mm held lift. One previously evaluated start 31 for every familiar instruction, all three seeds, both prefix drivers. Only completion after a trigger enters the primary conditional comparison. Also publish all 180 source attempts, including no-trigger cases. This exploratory follow-up was prompted by the observed primary camera comparison.",
        history="Before the fork use each source prefix's original issued commands. Encode the recipient's required twelve real historical images using its own frozen network and projection; preserve each preceding applied command and measured state. Confirm all recorded images, controls, physical traces and state through the fork. Repeat the original source camera and actor on eligible task-0 seed-11 episodes as exact replay controls. The diagnostic alone reads privileged lift labels. Neither trained policy receives an event label.",
        weights={f"{a}_{s}":sha(root/a/"models"/f"{a}_{s}.pt") for a in ARMS for s in SEEDS},
        cameras={a:sha(root/"weights"/f"{a}.pt") for a in ARMS},jobs=jobs)
    sealed(protocol,data)
    return data


def forced_prefix(reference, fork_tick):
    class ForkController(Controller):
        def step(self,z,q,tick):
            if tick>=fork_tick:
                return super().step(z,q,tick)
            self.hist.append((z.copy(),q.copy(),self.previous.copy(),tick))
            self.previous=reference["a"][tick].copy()
            if tick%10:
                return self.previous,None
            j=tick//10
            self.plan=reference["proposal"][j].copy()
            return self.previous,torch.from_numpy(reference["memory"][j][None])
    return ForkController


@torch.inference_mode()
def run(root,width,port):
    spec=register(root); home=root/"lift_fork"
    torch.set_float32_matmul_precision("highest");inp=root/"inputs"
    sys.path.insert(0,str(inp));from sim_client import Sim
    pool=ThreadPoolExecutor(width)
    def start(i):
        return Sim(port=port+i,server=str(inp/"server.py"),log=str(home/"logs"/f"native_{i}.log"))
    envs=list(pool.map(start,range(width)))
    try:
        for dest in ARMS:
            os.environ["INERTIA_V1C"]=str(root/"weights"/f"{dest}.pt")
            sensor=CanonicalBF16(root/dest,"v1c")
            for seed in SEEDS:
                weight=root/dest/"models"/f"{dest}_{seed}.pt";wh=sha(weight)
                assert wh==spec["weights"][f"{dest}_{seed}"]
                model=read_actor(weight)
                jobs=[j for j in spec["jobs"] if j["seed"]==seed and j["trigger"] is not None and (j["source"]!=dest or j["placebo"])]
                jobs=[(j,home/"native"/(j["tag"]+"_to_"+dest+".npz")) for j in jobs]
                jobs=[v for v in jobs if not v[1].exists()]
                for start_idx in range(0,len(jobs),width):
                    pack=jobs[start_idx:start_idx+width]
                    def reset(item):
                        i,(c,_)=item
                        return envs[i].fresh_reset(c["suite"],c["task"],c["init"])
                    obs=list(pool.map(reset,enumerate(pack)))
                    trials={};refs={};frames={};first_live={}
                    for i,((c,_),state) in enumerate(zip(pack,obs)):
                        source=root/c["source"]/"native"/(c["tag"]+".npz")
                        assert sha(source)==c["reference"]
                        with np.load(source) as f:
                            ref={k:f[k] for k in ("a","q","img","z","launch","memory","proposal","start")}
                        refs[i]=ref
                        first_live[i]=max(0,c["trigger"]-model.cfg.history+1)
                        trial=observe_trial(envs[i],sensor,model,root/dest,f"{dest}_{seed}",c,state,sha(home/"protocol.json"),
                                            forced_prefix(ref,c["trigger"]),wh)
                        trials[i]=trial;frames[i]=next(trial)
                    tick=0
                    while frames:
                        ids=list(frames);need=[i for i in ids if tick>=first_live[i]]
                        live=dict(zip(need,sensor.encode([frames[i] for i in need]))) if need else {}
                        commands={}
                        for i in ids:
                            z=live[i] if i in live else refs[i]["z"][tick]
                            commands[i]=trials[i].send(z)
                        advances=list(pool.map(lambda i:envs[i].step(commands[i]),ids))
                        for i,state in zip(ids,advances):
                            try:frames[i]=trials[i].send(state)
                            except StopIteration as end:
                                out=end.value
                                out.update(recipient=dest,recipient_encoding_from=first_live[i])
                                # Remove the optional (None) field; only reached lift decisions enter here.
                                out["first_lift"]=int(out["first_lift"])
                                store(pack[i][1],out);del frames[i]
                                print(pack[i][1].stem,out["steps"],int(out["success"]),flush=True)
                        tick+=1
            del sensor;torch.cuda.empty_cache()
    finally:
        list(pool.map(lambda env:env.close(),envs));pool.shutdown()
    (home/"native.complete").write_text("Exchanged continuations and source replay controls complete.\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--register",action="store_true")
    p.add_argument("--width",type=int,default=4);p.add_argument("--port",type=int,default=23760)
    a=p.parse_args()
    if a.register:register(a.root)
    else:run(a.root,a.width,a.port)
