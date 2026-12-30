"""Measure the full controller on a common public observation tape, including camera encoding."""
from collections import deque
import json
from pathlib import Path
import time

import numpy as np
import torch

from model import Expert,H,L,words
from anticipation import AnticipatingExpert


def timing(fn):
    torch.cuda.synchronize()
    start=time.perf_counter_ns()
    result=fn()
    torch.cuda.synchronize()
    return result,(time.perf_counter_ns()-start)/1e6


@torch.inference_mode()
def run(model,frames,mode,rule):
    past=deque(maxlen=2*L-1);queue=None;start=0
    totals={k:[] for k in ("camera_ms","mix_clock_ms","motor_ms")}
    wall=[];issued=[];indices=[]
    images,q,previous,text,noise=frames
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for t in range(len(q)):
            begin=time.perf_counter_ns()
            age=t-start
            if rule=="lazy_fixed":
                if t%10==0:
                    idx=(torch.arange(-2*(L-1),1,2,device=q.device)+t).clamp_min(0)
                    vision,ms=timing(lambda:model.vision(images[idx]))
                    h,mix=timing(lambda:model.history(vision[None],q[idx][None],previous[idx][None],text)[0,-1][None])
                    totals["camera_ms"].append(ms);totals["mix_clock_ms"].append(mix)
                call=t%10==0
            else:
                vision,ms=timing(lambda:model.vision(images[t]))
                totals["camera_ms"].append(ms)
                past.append(vision)
                items=([past[0]]*(2*L-1-len(past))+list(past))[::2]
                idx=(torch.arange(-2*(L-1),1,2,device=q.device)+t).clamp_min(0)
                def mix():
                    h=model.history(torch.stack(items)[None],q[idx][None],previous[idx][None],text)
                    test=0.
                    if mode!="fixed" and 3<=age<H:
                        test=float(model.score(h,queue,torch.tensor([age],device=q.device),last))
                    return h[:,-1],test
                (h,value),ms=timing(mix);totals["mix_clock_ms"].append(ms)
                call=t==0 or (age==10 if mode=="fixed" else (age>=H or (age>=3 and value>float(model.threshold))))
            if call:
                last=h;start=t;indices.append(t)
                queue,ms=timing(lambda:model.physical(model.forecast(h,noise[t:t+1],4)))
                totals["motor_ms"].append(ms)
            issued.append(queue[0,t-start].float().cpu().numpy())
            torch.cuda.synchronize();wall.append((time.perf_counter_ns()-begin)/1e6)
    return dict(calls=len(indices),ticks=len(q),wall_ms=sum(wall)/len(wall),
                wall_p90=float(np.quantile(wall,.9)),components_per_control={k:sum(v)/len(q) for k,v in totals.items()}),np.array(issued)


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    base=Path("/workspace/fair_flow")
    names={r["task_index"]:r["task"] for r in map(json.loads,(base/"public_tasks.jsonl").read_text().splitlines())}
    public=json.loads((base/"episodes.json").read_text())
    selected=[r for r in public if r["split"]=="validation"][:4]
    banks=[]
    for row in selected:
        with np.load(base/"data"/f"ep{row['id']}.npz") as z:
            n=min(96,len(z["q"]))
            banks.append((torch.tensor(z["rgb"][:n],device="cuda"),torch.tensor(z["q"][:n],device="cuda"),
                          torch.tensor(np.concatenate([np.zeros((1,7),"f"),z["a"][:n-1]]),device="cuda"),
                          torch.tensor([words(names[row["task"]])],device="cuda"),
                          torch.randn(n,H,7,device="cuda",generator=torch.Generator(device="cuda").manual_seed(row["id"]+42))))
    for path,kind in ((base,Expert),(Path("/workspace/fair_anticipation"),AnticipatingExpert)):
        result={}
        for mode in ("fixed","direct","turn"):
            ck=path/"runs"/(mode+"_11")/"step9600.pt"
            model=kind(mode).cuda().eval()
            model.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True)["weights"])
            measured={}
            rules=("dense","lazy_fixed") if mode=="fixed" else ("dense",)
            actions={}
            for schedule in rules:
                run(model,tuple(v[:24] if i!=3 else v for i,v in enumerate(banks[0])),mode,schedule)
                metrics=[];actions[schedule]=[]
                for frame in banks:
                    stat,a=run(model,frame,mode,schedule)
                    metrics.append(stat);actions[schedule].append(a)
                measured[schedule]=metrics
            if len(rules)==2:
                diff=[abs(a-b) for a,b in zip(actions["dense"],actions["lazy_fixed"])]
                measured["implementation_error"]=dict(maximum=max(float(d.max()) for d in diff),
                    gripper_disagreements=sum(int((d[:,-1]>0).sum()) for d in diff))
            result[mode]=measured
        result["device"]=torch.cuda.get_device_name()
        result["episodes"]=[r["id"] for r in selected]
        result["scope"]="One control at batch 1; real camera, measured robot state, previous demonstration command; fixed common input, physical outcomes are evaluated separately. Host/cuda sync per component. Excludes simulation, image capture/resize and network."
        (path/"latency.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":main()

