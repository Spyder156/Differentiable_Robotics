"""Verify and expose every coordinate contributing to the held-out motor utility."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fit import encode,read_actor,save,sha


@torch.no_grad()
def run(root,parent):
    torch.set_num_threads(2);torch.set_float32_matmul_precision("highest");torch.cuda.set_per_process_memory_fraction(.18)
    data=encode(root,parent);traces={};audit={}
    for kind in ("turn","direct"):
        for seed in (11,22,33):
            name=f"{kind}_adapted_{seed}"
            receipt=json.loads((root/"fits"/(name+".json")).read_text())
            actor=read_actor(parent/"models"/f"bidi_{seed}.pt").eval()
            ck=torch.load(root/"fits"/(name+".pt"),weights_only=True,map_location="cuda")
            miss,extra=actor.load_state_dict(ck["mixer"],strict=False)
            assert not extra and not any(k=="pos" or k.startswith(("visual.","context.")) for k in miss)
            head=nn.Linear(192,1).cuda();head.load_state_dict(ck["head"])
            paths=[];values=[];preds=[]
            for i in range(0,240,24):
                z,q,u,t,l=[b[i:i+24] for b in data]
                def join(v):return torch.cat([v[:,j:j+12] for j in (0,4,8)])
                a,b,c=actor.mix(join(z),join(q),join(u),join(t),l.repeat(3,1))[:,-1].chunk(3)
                v=(F.normalize(F.normalize(c-b,dim=-1)-F.normalize(b-a,dim=-1),dim=-1)
                   if kind=="turn" else F.normalize(c,dim=-1))
                paths.append(torch.stack((a,b,c),dim=1).cpu().numpy())
                values.append(v.cpu().numpy());preds.extend(head(v).squeeze(1).cpu().tolist())
            full=np.concatenate(paths);feature=np.concatenate(values)
            weight=head.weight[0].cpu().numpy();bias=float(head.bias.item())
            maxerr=float(np.max(np.abs(np.asarray(preds)-np.asarray(receipt["prediction"]))))
            contribution=float(np.max(np.abs(feature@weight+bias-np.asarray(preds))))
            assert maxerr<2e-5 and contribution<2e-5,(maxerr,contribution)
            traces[name+"_path"]=full;traces[name+"_feature"]=feature;traces[name+"_weight"]=weight
            traces[name+"_bias"]=np.array(bias)
            audit[name]=dict(verification_max_abs=maxerr,coordinate_sum_max_abs=contribution,
                             fit=receipt["checkpoint"],seed=seed,dimension=len(weight))
    out=root/"trace.npz"
    with out.open("wb") as f:np.savez_compressed(f,**traces)
    save(root/"trace.json",dict(fits=audit,rows=240,file=sha(out),meaning="Three latest tokens emitted from twelve genuine observations each, four control ticks apart. An adapted gate sums all coordinate products plus its bias. The live decision averages the utilities from three separately trained motors."))


if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[2]))

