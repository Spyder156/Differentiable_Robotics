"""Does the forecast use command order? Replay four inputs against identical recorded futures."""
import json
from pathlib import Path

import numpy as np
import torch

from anticipation import AnticipatingExpert,MEASURED
from model import D,H,L,words

BASE=Path("/workspace/fair_flow");ROOT=Path("/workspace/fair_anticipation")


def measured(img,q,model):
    visual=img.reshape(*img.shape[:-4],2,4,16,4,16,3).float().mean((-4,-2)).flatten(-4)/255.
    return torch.cat((visual,(q-model.q_mean)/model.q_sd),-1)


def inputs(row,names):
    with np.load(BASE/"data"/f"ep{row['id']}.npz") as z:
        rgb=torch.tensor(z["rgb"],device="cuda");q=torch.tensor(z["q"],device="cuda")
        a=torch.tensor(z["a"],device="cuda")
    usable=len(q)-H
    if usable<1:return
    start=torch.linspace(0,usable-1,min(12,usable),device=q.device).round().long().unique()
    t=(start[:,None]+torch.arange(-2*(L-1),1,2,device=q.device)).clamp_min(0)
    prev=a[(t-1).clamp_min(0)].clone();prev[t==0]=0
    text=torch.tensor([words(names[row["task"]])],device=q.device).expand(len(start),-1)
    offsets=torch.arange(H,device=q.device)
    ticks=start[:,None]+offsets
    future=start[:,None]+torch.tensor([1,4,8,12,20],device=q.device)
    shifted=(start+max(1,usable//2))%usable
    plan=a[ticks]
    yield rgb[t],q[t],prev,text,rgb[future],q[future],plan,a[shifted[:,None]+offsets],row["task"],row["id"]


@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("high")
    names={r["task_index"]:r["task"] for r in map(json.loads,(BASE/"public_tasks.jsonl").read_text().splitlines())}
    spec=[r for r in json.loads((BASE/"episodes.json").read_text()) if r["split"]=="validation"]
    models={}
    for seed in (11,22,33):
        for mode in ("fixed","direct","turn"):
            p=ROOT/"runs"/(mode+"_"+str(seed))/"step9600.pt"
            m=AnticipatingExpert(mode).cuda().eval()
            m.load_state_dict(torch.load(p,weights_only=True,map_location="cpu")["weights"])
            models[mode+"_"+str(seed)]=m
    rows=[]
    offsets=torch.tensor([0,3,7,11,19],device="cuda")
    for r in spec:
        for views,q,prior,text,future,fq,plan,wrong,tid,eid in inputs(r,names):
            for key,m in models.items():
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    launch=m.history(m.vision(views),q,prior,text)[:,-1]
                    target=measured(future,fq,m)-launch[:,None,D:]
                    alt=plan.clone();alt[...,6]=wrong[...,6]
                    z={}
                    for input_type,commands in (("measured",plan),("reversed_order",plan.flip(1)),("other_phase",wrong),
                                                ("other_gripper",alt),("persistence",None)):
                        prediction=m.anticipate(launch,commands)[:,offsets] if commands is not None else torch.zeros_like(target)
                        error=(prediction.float()-target).square()
                        z[input_type]=torch.stack([error[:,:,:48].mean((0,2)),error[:,:,48:96].mean((0,2)),
                                                  error[:,:,96:102].mean((0,2)),error[:,:,102:].mean((0,2))],-1).cpu().tolist()
                rows.append(dict(model=key,task=tid,episode=eid,starts=len(plan),mse=z))
    dest=ROOT/"command_probe.json"
    dest.write_text(json.dumps(dict(offsets=(offsets+1).tolist(),columns=["exterior","wrist","normalized_eef","normalized_jaw"],
             perturbations="Reordered or phase-shifted commands are alternative inputs to the forecast, scored against the unchanged recorded future. This is a predictive input-use test.",rows=rows))+"\n")
    print(len(rows),"model-episodes",flush=True)


if __name__=="__main__":main()

