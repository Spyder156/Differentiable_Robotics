"""Lock per-instruction and global constant schedules using only training demonstrations."""
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
import torch

from adapter import HISTORY, load


def vote(values):
    counts=Counter(values)
    return max((8,6,10),key=lambda age:counts[age])


def main(root):
    torch.set_num_threads(1);torch.backends.mha.set_fastpath_enabled(False)
    spec=json.loads((root/"protocol.json").read_text())
    tasks=json.loads((root/"tasks.json").read_text())
    train=[i for i,r in enumerate(spec["rows"]) if r["split"]=="train"]
    with np.load(root/"vision_features.npz") as src:
        views=torch.from_numpy(src["features"][train][:,HISTORY]).float()
        states=torch.from_numpy(src["states"][train][:,HISTORY]).float()
    out={}
    for kind in ("direct","turn"):
        m=load(root,kind)
        with torch.inference_mode():
            path=m.mix(views.flatten(0,1),states.flatten(0,1)).reshape(len(train),4,3,96)
            early=m.logit(path[:,1],6,kind).numpy()>0
            middle=m.logit(path[:,2],8,kind).numpy()>0
        ages=np.where(early,6,np.where(middle,8,10))
        groups=defaultdict(list)
        for idx,age in zip(train,ages):
            name=tasks[str(spec["rows"][idx]["task"])].lower().replace("_"," ").strip()
            groups[name].append(int(age))
        out[kind]=dict(global_age=vote(ages.tolist()),histogram={str(a):int((ages==a).sum()) for a in (6,8,10)},
                       instructions={name:vote(values) for name,values in groups.items()},
                       weights=hashlib.sha256((root/(kind+".pt")).read_bytes()).hexdigest())
    (root/"training_schedules.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":main(Path(sys.argv[1]))
