"""Validate native singleton scores against the original batched outcome-trained computation."""
from pathlib import Path
import argparse
import numpy as np
import torch
from attention_motor import Refiner
from live import CreditSelector
from run import load_sensors,write_json,digest


def verify(native,root,parent_path):
    parent=Refiner.load(parent_path);data=load_sensors(native,"validation",parent);out={}
    for mode in ("trained_turn","trained_state"):
        deployed=CreditSelector(parent,root,mode)
        with torch.inference_mode():reference=torch.stack([net(*data["tensor"]) for net in deployed.nets]).mean(0).numpy()
        values=[]
        for name in data["ids"]:
            with np.load(native/"forks/validation/exposed"/(name+".npz")) as z:
                parent.set_goal_text(str(z["instruction"]))
                s=deployed.score9(parent,z["rgb9"],z["q9"],z["prev9"],z["robot"],z["held"])
                values.append([s["extra_pass"],s["refresh"]])
        values=np.array(values);cost=list(deployed.prices.values())
        err=np.abs(values-reference);out[mode]=dict(rows=len(values),max_abs=float(err.max()),decisions_disagree=int(np.sum((reference>cost)!=(values>cost))))
        assert err.max()<2e-5 and out[mode]["decisions_disagree"]==0
    write_json(root/"native_live_parity.json",dict(weights=digest(root/"training.json"),results=out))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("native",type=Path);p.add_argument("root",type=Path);p.add_argument("parent",type=Path)
    a=p.parse_args();torch.set_num_threads(2);verify(a.native,a.root,a.parent)
