"""Factor history revision before and after a complete window of real measurements."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import sys

import numpy as np
import torch

from native import Camera,Controller,atomic_json,observe_trial,read_actor
from revision import restored
from register import sha
from vector import store


MODES=("full","prefix","mature_prefix","startup_prefix","reset_prefix")
SEEDS=(11,22,33)


def uses_prefix(mode,t):
    return mode=="prefix" or (mode=="mature_prefix" and t>=20) or (mode=="startup_prefix" and t<20) or (mode=="reset_prefix" and t==0)


def design(root):
    for d in ("native","logs"): (root/d).mkdir(exist_ok=True)
    path=root/"protocol.json"
    if path.exists():
        data=json.loads(path.read_text());assert data["program"]==sha(Path(__file__))
        return data
    assert not list((root/"native").glob("*.npz"))
    parents={s:json.loads((root/"parents"/f"bidi_{s}.json").read_text()) for s in SEEDS}
    weights={s:sha(root/"models"/f"bidi_{s}.pt") for s in SEEDS}
    camera=sha(Path(os.environ["INERTIA_V1C"]))
    assert all(v["camera"]==camera and v["weights"][f"bidi_{s}"]==weights[s] for s,v in parents.items())
    cases=[]
    for cohort,ids,starts in (("original",(3,7),(6,46)),("replication",(2,8),(20,38))):
        for suite in ("spatial","object","goal","10"):
            for task in ids:
                for init in starts:
                    cases.append(dict(cohort=cohort,suite=suite,task=task,init=init,exposure="unseen" if suite=="10" else "familiar"))
    d=dict(cases=cases,modes=list(MODES),seeds=list(SEEDS),weights=weights,camera=camera,program=sha(Path(__file__)),implementation={p.name:sha(p) for p in (root/"code").glob("*.py") if p.name not in ("maturity.py","score_maturity.py")},
        intervention="Five readouts of the same frozen bidirectional ACT, each executing ten commands per query. Full always revises the eleven old tokens; prefix always uses their prefix reading. Mature-prefix is identical to full at ticks zero and ten, then switches to prefix at tick twenty, when every token comes from a different observed time. Startup-prefix reverses that assignment. Reset-prefix changes only the very first query, whose twelve input slots repeat exactly one observed frame. The current token stays fully revised in every arm.",
        assessment="After detecting an action difference on an all-copy reset window, rerun all five conditions on the same GPU on both the original and the disjoint replication roster. Primary contrast full versus mature-prefix, which holds all startup commands and states fixed. Compare the reciprocal and reset-only assignments, all actual applied controls and terminal goals. Each cohort has 8 instructions and 16 physical starts, three ACT seeds. No retraining or retuning.")
    atomic_json(path,d);return d


class Intervention(Controller):
    def __init__(self,actor,lang,mode):
        super().__init__(actor,lang);self.mode=mode;self.latest=[];self.base=[];self.flags=[];self.times=[]
    def step(self,z,q,t):
        self.hist.append((z.copy(),q.copy(),self.previous.copy(),t));memory=None
        if t%10==0:
            obs=self.batch();stamps=obs[3][0]
            unique=int(torch.unique(stamps).numel());assert unique==(1 if t==0 else 11 if t==10 else 12)
            use=uses_prefix(self.mode,t)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                memory,normal=restored(self.actor,obs,"prefix_only" if use else "revised")
                commands=self.actor.plan(memory)[0].float()
                complete=self.actor.native(self.actor.plan(normal)[0].float())[0].cpu().numpy()
            self.plan=self.actor.native(commands)[0].cpu().numpy();self.age=0
            assert torch.equal(memory[:,-1],normal[:,-1])
            self.latest.append(normal[0,-1].half().cpu().numpy());self.base.append(complete)
            self.flags.append(use);self.times.append(stamps.cpu().numpy())
        cmd=self.plan[self.age].copy();self.previous=cmd;self.age+=1
        return cmd,memory
    def measurements(self):
        return dict(normal_current=np.stack(self.latest),source_full_plan=np.stack(self.base),
                    used_prefix=np.array(self.flags),observation_ticks=np.stack(self.times))


@torch.inference_mode()
def parity(root):
    p=root/"parity.json"
    if p.exists():return
    cam=Camera(root/"inputs",Path(os.environ["INERTIA_V1C"]))
    actor=read_actor(root/"models/bidi_11.pt");stats={}
    for label,mode in (("revised","full"),("prefix_only","prefix")):
        with np.load(root/"source_probe"/f"spatial_t03_i06_bidi_{label}_11.npz") as f:
            ctr=Intervention(actor,cam.language[int(f["task_index"])],mode)
            pred=[];ref=f["a"]
            for t,(z,q) in enumerate(zip(f["z"],f["q"])):
                cmd,_=ctr.step(z,q,t);pred.append(cmd);ctr.previous=ref[t].copy()
            stats[mode]=dict(controls=len(ref),exact=bool(np.array_equal(np.stack(pred),ref)))
            assert stats[mode]["exact"],stats
    with np.load(root/"source_probe/source_pixels.npz") as f:
        rgb=f["rgb"];ref=f["expected"].astype("f")
    z=np.concatenate([cam.encode(rgb[j:j+8]) for j in range(0,len(rgb),8)]).astype("f")
    cos=float(((z*ref).sum(1)/(np.linalg.norm(z,axis=1)*np.linalg.norm(ref,axis=1))).min())
    assert cos>.998
    atomic_json(p,dict(actions=stats,camera_min_cosine=cos))


@torch.inference_mode()
def run(root,width):
    torch.set_float32_matmul_precision("highest");spec=design(root);parity(root)
    sys.path.insert(0,str(root/"inputs"));from sim_client import Sim
    cam=Camera(root/"inputs",Path(os.environ["INERTIA_V1C"]));pool=ThreadPoolExecutor(width)
    envs=list(pool.map(lambda i:Sim(port=23900+i,server=str(root/"inputs/server.py"),log=str(root/"logs"/f"sim_{i}.log")),range(width)))
    try:
        for s in SEEDS:
            model=read_actor(root/"models"/f"bidi_{s}.pt")
            for mode in MODES:
                jobs=[(c,root/"native"/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{mode}_{s}.npz") for c in spec["cases"]]
                jobs=[v for v in jobs if not v[1].exists()]
                for j in range(0,len(jobs),width):
                    pack=jobs[j:j+width]
                    states=list(pool.map(lambda pair:envs[pair[0]].fresh_reset(pair[1][0]["suite"],pair[1][0]["task"],pair[1][0]["init"]),enumerate(pack)))
                    gen={i:observe_trial(envs[i],cam,model,root,mode+"_"+str(s),c,x,sha(root/"protocol.json"),
                                lambda a,l:Intervention(a,l,mode),spec["weights"].get(str(s),spec["weights"].get(s))) for i,((c,_),x) in enumerate(zip(pack,states))}
                    frames={i:next(g) for i,g in gen.items()}
                    while frames:
                        ids=list(frames);z=cam.encode([frames[i] for i in ids]);cmds=[gen[i].send(v) for i,v in zip(ids,z)]
                        obs=list(pool.map(lambda v:envs[v[0]].step(v[1]),zip(ids,cmds)))
                        for i,x in zip(ids,obs):
                            try:frames[i]=gen[i].send(x)
                            except StopIteration as end:
                                store(pack[i][1],end.value);del frames[i];print(pack[i][1].stem,int(end.value["success"]),flush=True)
    finally:
        list(pool.map(lambda e:e.close(),envs));pool.shutdown()
    (root/"native.complete").write_text("480 native maturity interventions.\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("root",type=Path);parser.add_argument("--register",action="store_true");parser.add_argument("--width",type=int,default=6)
    args=parser.parse_args()
    if args.register:design(args.root)
    else:run(args.root,args.width)
