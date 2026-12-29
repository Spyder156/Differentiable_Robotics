"""Cross actual exterior images and genuine robot feedback from same-command siblings."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F

from fit import encode,read_actor,save,sha
from fit_fixed import tangent,states


@torch.no_grad()
def run(root):
    base=root.parent;credit=base/"recovery_credit";parent=base/"token_recall";fresh=base/"recovery_replication";fixed=base/"fixed_cutter"
    torch.set_num_threads(2);torch.set_float32_matmul_precision("highest");torch.cuda.set_per_process_memory_fraction(.18)
    if not (root/"sensors.npz").exists():shutil.copyfile(credit/"sensors.npz",root/"sensors.npz")
    hist=encode(root,parent)
    assert json.loads((root/"camera_receipt.json").read_text())["embedding"]==json.loads((credit/"camera_receipt.json").read_text())["embedding"]
    rows=json.loads((credit/"rows.json").read_text())[60:]
    fresh_order=json.loads((fresh/"sensor_rows.json").read_text())
    keys={d["id"]:d for d in map(json.loads,(fresh/"cases.jsonl").read_text().splitlines())}
    for entry in fresh_order:
        d=keys[entry["id"]]
        rows.append(dict(id=d["id"],task=d["task_name"],initial=d["init"],mode=d["mode"],heldout=d["heldout"]))
    with np.load(fresh/"embedding.npz")as f:
        joined=[torch.cat([v[60:],torch.as_tensor(f[k],device="cuda",dtype=v.dtype)]) for k,v in zip(("z","q","prev","ticks","language"),hist)]
    ids=[r["id"] for r in rows];nom={(r["task"],r["initial"]):i for i,r in enumerate(rows) if r["mode"]=="nominal"}
    n=torch.as_tensor([nom[r["task"],r["initial"]] for r in rows],device="cuda")
    assert len(nom)==54 and len(rows)==270
    z,q,u,t,l=joined
    for label,data in (("language",l),("ticks",t),("applied controls",u)):assert torch.equal(data,data[n]),label
    inputs={"actual":(z,q),"nominal":(z[n],q[n]),"video_only":(z,q[n]),"robot_only":(z[n],q),
            "arm_only":(z[n],torch.cat((q[:,:,:6],q[n,:,6:]),dim=-1)),
            "fingers_only":(z[n],torch.cat((q[n,:,:6],q[:,:,6:]),dim=-1))}
    result={};audit={}
    names=("fixed_angle","fixed_signed","adapted_turn","adapted_direct")
    for name in names:
        result[name]={k:[] for k in inputs}
        for seed in (11,22,33):
            actor=read_actor(parent/"models"/f"bidi_{seed}.pt").eval()
            if name.startswith("fixed"):
                kind=name.split("_")[1];f=fixed/"fits"/f"{kind}_true_{seed}"
                fit=json.loads(f.with_suffix(".json").read_text())
                state=torch.load(f.with_suffix(".pt"),map_location="cuda",weights_only=True)
                head=torch.load(credit/"fits"/f"turn_frozen_{seed}.pt",map_location="cuda",weights_only=True)["head"]
                lut=dict(zip(fit["ids"],fit["prediction"]));expected=np.array([lut[i] for i in ids])
            else:
                kind=name.split("_")[1];f=credit/"fits"/f"{kind}_adapted_{seed}.pt"
                ck=torch.load(f,map_location="cuda",weights_only=True);state=ck["mixer"];head=ck["head"]
                fit=json.loads(f.with_suffix(".json").read_text())
                live=json.loads((fresh/"choices.json").read_text())
                expected=np.r_[fit["prediction"][60:],[live[i][kind+"/adapted/positive"]["per_seed"][(11,22,33).index(seed)] for i in ids[180:]]]
            missing,extra=actor.load_state_dict(state,strict=False)
            assert not extra and not any(k=="pos" or k.startswith(("visual.","context.")) for k in missing)
            for channel,(camera,robot) in inputs.items():
                arr=[camera,robot,u,t,l];out=[]
                for i in range(0,len(ids),24):
                    ix=torch.arange(i,min(i+24,len(ids)),device="cuda")
                    if name=="adapted_direct":
                        feature=F.normalize(states(actor,arr,ix)[-1],dim=-1)
                        val=F.linear(feature,head["weight"],head["bias"]).squeeze(1)
                    else:
                        signed,bend=tangent(actor,arr,ix)
                        val=((bend-fit["source_median"])/fit["source_scale"]).tanh() if name=="fixed_angle" else F.linear(signed,head["weight"],head["bias"]).squeeze(1)
                    out.extend(val.cpu().tolist())
                if channel=="actual":
                    err=float(np.max(np.abs(expected-out)));assert err<.0002,(name,seed,err)
                    audit[name+"/"+str(seed)]=err
                result[name][channel].append(out)
            del actor;torch.cuda.empty_cache()
            print(name,seed,"complete",flush=True)
    save(root/"predictions.json",dict(ids=ids,rows=rows,nominal_index=n.cpu().tolist(),models=result,numerical_checks=audit,
        shared_ticks_commands_language=270,source=sha(credit/"sensors.npz"),fresh=sha(fresh/"embedding.npz"),protocol=sha(root/"protocol.json")))


if __name__=="__main__":run(Path(sys.argv[1]))

