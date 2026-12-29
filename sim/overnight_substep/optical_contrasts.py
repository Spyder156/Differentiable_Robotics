"""Pair encoders by physical instruction within the calibrated high-density render."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def run(root):
    f=root/"scores.json"
    data=json.loads(f.read_text())
    result={}
    for route in ("native","f256","f448","f896","rounded896"):
        for h in (1,2,4,8):
            for a,b in (("ordered","static"),("ordered","dino"),("static","dino"),("dino2304","dino")):
                x=[]
                for scene in data["per_case"].values():
                    left,right=[scene[k+"/"+route][str(h)]["mean_angle"] for k in (a,b)]
                    if left is not None and right is not None:x.append(left-right)
                v=np.array(x)
                boot=np.random.default_rng(339).choice(v,(10000,len(v))).mean(1)
                result[f"{route}/{h}/{a}-{b}"]=dict(tasks=len(v),mean_degrees=float(v.mean()),interval=np.quantile(boot,[.025,.975]).tolist())
    p=root/"encoder_contrasts.json"
    t=p.with_suffix(".part")
    t.write_text(json.dumps(dict(source=hashlib.sha256(f.read_bytes()).hexdigest(),estimates=result),indent=2))
    t.replace(p)


if __name__=="__main__":
    run(Path(sys.argv[1]))
