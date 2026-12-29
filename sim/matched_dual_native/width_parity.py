"""Verify that a bigger set of independent native clients leaves camera arithmetic byte-identical."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from native_dual import Sensor

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    torch.set_float32_matmul_precision("highest");s=Sensor(a.root,"ordered")
    with np.load(a.root/"source/ordered/sensor_pairs.npz") as f:front,wrist=f["front_rgb"],f["wrist_rgb"]
    pairs=[s.encode_pair(front[i:i+8],wrist[i:i+8]) for i in range(0,len(front),8)]
    reference=[np.concatenate([x[j]for x in pairs]) for j in range(2)]
    n=min(16,len(front));measure={}
    for width in (1,8,12,16):
        idx=np.arange(width)%n
        now=s.encode_pair(front[idx],wrist[idx]);values=[]
        for j in range(2):
            err=np.max(np.abs(now[j].astype("f")-reference[j][idx].astype("f")))
            values.append(float(err))
        measure[width]=values
    assert max(x for measured in measure.values() for x in measured)==0,measure
    a.output.write_text(json.dumps(dict(source_frames=n,fields=["exterior","wrist"],max_abs=measure),indent=2)+"\n")
