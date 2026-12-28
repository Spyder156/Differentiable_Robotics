"""Replay full-resolution mixer coordinates from each causal observation prefix."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from joint import JointActor
from protocol import sha


@torch.inference_mode()
def run(root):
    out=root/"representation_parts";out.mkdir(exist_ok=True)
    model=JointActor("turn").cuda().eval()
    weight=root/"models/turn_11.pt"
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True)["state"])
    with np.load(root/"inputs/text_clip.npz") as a:
        langs=torch.tensor((a["tokens"]*a["mask"][...,None]).sum(1)/a["mask"].sum(1)[:,None],device="cuda",dtype=torch.float32)
    report={}
    cases=[("goal_t08_i18",10,17),("goal_t09_i18",11,14)]
    for name,task,other in cases:
        file=root/"native/turn_11_turn"/(name+".npz")
        with np.load(file) as f:
            q,z,u=f["q"],f["z"],f["a"]
            assert int(f["task_index"])==task
            prev=np.concatenate([np.zeros((1,7),"f"),u[:-1]])
            boundaries=f["boundary_ticks"];observed=f["turn"];truth=f["success"].item()
        streams={k:[] for k in ("raw","learned","enriched","alternate","revised_triple","turn","alternate_turn")}
        for tick in range(len(q)):
            ids=np.maximum(0,tick+np.arange(-7,1))[None]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                args=[torch.tensor(a[ids],device="cuda").float() for a in (z,q,prev)]+[torch.tensor(ids,device="cuda")]
                h,path=model.observe(*args,langs[task].reshape(1,-1))
                h2,p2=model.observe(*args,langs[other].reshape(1,-1))
                bend=model.hazard(h,path)[1];b2=model.hazard(h2,p2)[1]
                raw=(args[0]-model.vm)/model.vs
            for k,v in [("raw",raw[0,-1]),("learned",(path-raw)[0,-1]),("enriched",path[0,-1]),("alternate",p2[0,-1]),("revised_triple",path[0,-3:])]:
                streams[k].append(v.float().cpu().numpy().astype("f"))
            streams["turn"].append(float(bend));streams["alternate_turn"].append(float(b2))
        err=float(np.max(np.abs(np.asarray(streams["turn"])[boundaries]-observed)))
        assert err<1e-5,(name,err)
        dest=out/(name+".npz")
        with dest.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f,**streams)
        dest.with_suffix(".part").replace(dest)
        report[name]=dict(native_file=sha(file),checkpoint=sha(weight),vector_file=sha(dest),n=len(q),goal=task,alternative_goal=other,
                          success=truth,actual_decisions=len(boundaries),max_error_on_recorded_boundary_bend=err)
    (out/"traces.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    run(Path(sys.argv[1]))

