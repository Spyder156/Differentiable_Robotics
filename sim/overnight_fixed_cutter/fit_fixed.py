"""Move only the mixer under a fixed physical bend rule or a fixed signed readout."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from fit import encode,read_actor,save,sha


def states(actor,data,idx):
    z,q,u,t,l=[v[idx] for v in data]
    def join(v):return torch.cat([v[:,s:s+12] for s in (0,4,8)])
    return actor.mix(join(z),join(q),join(u),join(t),l.repeat(3,1))[:,-1].chunk(3)


def tangent(actor,data,idx):
    a,b,c=states(actor,data,idx)
    d=F.normalize(c-b,dim=-1)-F.normalize(b-a,dim=-1)
    return F.normalize(d,dim=-1),.5*d.norm(dim=-1)


def run(root):
    torch.set_num_threads(2);torch.set_float32_matmul_precision("highest");torch.cuda.set_per_process_memory_fraction(.18)
    old=root.parent/"recovery_credit";parent=root.parent/"token_recall";fresh=root.parent/"recovery_replication"
    assert (fresh/"embedding_complete.json").exists() and not (root/"goals.json").exists()
    link=root/"sensors.npz"
    if not link.exists():__import__("shutil").copyfile(old/"sensors.npz",link)
    data=encode(root,parent)
    assert json.loads((root/"camera_receipt.json").read_text())["embedding"]==json.loads((old/"camera_receipt.json").read_text())["embedding"]
    with np.load(fresh/"embedding.npz") as f:
        fd=[torch.as_tensor(f[k],device="cuda",dtype=data[i].dtype) for i,k in enumerate(("z","q","prev","ticks","language"))]
    rows=json.loads((old/"rows.json").read_text());test=json.loads((fresh/"sensor_rows.json").read_text())
    ids=[r["id"] for r in rows+test];data=[torch.cat((v,q)) for v,q in zip(data,fd)]
    cal=json.loads((old/"calibration.json").read_text())
    y=np.array([cal[r["id"]]["decision"]-cal[r["id"]]["carry"] for r in rows[:60]],dtype=np.float32)
    pairs=defaultdict(list)
    for i,r in enumerate(rows[:60]):pairs[r["task"],r["mode"]].append(i)
    other=np.arange(60)
    for group in pairs.values():
        assert len(group)==2;other[group]=group[::-1]
    ys={k:torch.as_tensor(v,device="cuda") for k,v in (("true",y),("exchanged",y[other]))}
    save(root/"target_audit.json",dict(calibration_pairs=60,exchanged_positions=60,changed_targets=int((y!=y[other]).sum()),
        groups=len(pairs),calibration_sha=sha(old/"calibration.json"),source_ids=ids[:60]))
    out=root/"fits";out.mkdir(exist_ok=True)
    for seed in (11,22,33):
        w=parent/"models"/f"bidi_{seed}.pt"
        source=read_actor(w).eval()
        with torch.no_grad():
            original_bend=torch.cat([tangent(source,data,torch.arange(i,min(60,i+24),device="cuda"))[1] for i in range(0,60,24)])
        q25,median,q75=torch.quantile(original_bend,torch.tensor([.25,.5,.75],device="cuda")).cpu().tolist()
        scale=max(.05,q75-q25)
        headfile=old/"fits"/f"turn_frozen_{seed}.pt"
        head=torch.load(headfile,map_location="cuda",weights_only=True)["head"]
        for key in head:head[key].requires_grad_(False)
        del source
        schedule=np.random.default_rng(1009+seed).integers(0,60,(240,24))
        for kind in ("angle","signed"):
            for training in ("intact","true","exchanged"):
                name=f"{kind}_{training}_{seed}";dest=out/(name+".json")
                if dest.exists():continue
                actor=read_actor(w).eval()
                def utility(idx):
                    direction,bend=tangent(actor,data,idx)
                    if kind=="signed":score=F.linear(direction,head["weight"],head["bias"]).squeeze(1)
                    else:score=((bend-median)/scale).tanh()
                    return score,bend
                if training!="intact":
                    optim=torch.optim.AdamW(actor.parameters(),lr=.00001,weight_decay=.001)
                    for batch in schedule:
                        idx=torch.as_tensor(batch,device="cuda")
                        score,bend=utility(idx)
                        loss=F.mse_loss(score,ys[training][idx]);optim.zero_grad(set_to_none=True);loss.backward();optim.step()
                    del optim
                with torch.no_grad():
                    scores=[];bends=[]
                    for i in range(0,len(ids),24):
                        s,b=utility(torch.arange(i,min(i+24,len(ids)),device="cuda"))
                        scores.extend(s.cpu().tolist());bends.extend(b.cpu().tolist())
                assert np.isfinite(scores).all() and np.isfinite(bends).all()
                if kind=="signed" and training=="intact":
                    old_result=json.loads((old/"fits"/f"turn_frozen_{seed}.json").read_text())
                    assert np.max(np.abs(np.array(scores[:240])-old_result["prediction"]))<2e-5
                if training!="intact":
                    tmp=out/(name+".partial")
                    state={k:v.cpu() for k,v in actor.state_dict().items() if k=="pos" or k.startswith(("visual.","context."))}
                    torch.save(state,tmp);tmp.replace(out/(name+".pt"))
                save(dest,dict(ids=ids,prediction=scores,bend=bends,source_median=median,source_scale=scale,
                    fixed_signed_head=sha(headfile),source=sha(w),weights=sha(out/(name+".pt")) if training!="intact" else sha(w),
                    rule=kind,training=training,protocol=sha(root/"protocol.json")))
                del actor;torch.cuda.empty_cache()
                print(name,"complete",flush=True)
    fits={p.name:sha(p) for p in out.glob("*.json")};assert len(fits)==18
    save(root/"prediction_lock.json",dict(protocol=sha(root/"protocol.json"),fits=fits,fresh_prefixes=90,
           fresh_sensor_digest=sha(fresh/"embedding.npz"),source_sensor_digest=sha(root/"sensors.npz"),utc=__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()))


if __name__=="__main__":run(Path(sys.argv[1]))

