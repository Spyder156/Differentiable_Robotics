"""Test the physical-time input convention of clocks attached to the released motor."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from dataset import inputs
from rollout import Rules


@torch.inference_mode()
def run(root):
    torch.set_num_threads(1)
    stats=dict(np.load(root/"models/statistics.npz"))
    cases=[]
    for f in sorted((root/"reference").glob("*.npz")):
        with np.load(f) as d:
            t=len(d["action"])//2
            plan=d["plans"][np.searchsorted(d["cuts"],t,side="right")-1]
            cases.append(inputs(d["z"],d["q"],d["action"],d["language"],plan,t,float(d["rate"]),stats))
    batch=[torch.from_numpy(np.stack(v).astype("f")).cuda() for v in zip(*cases)]
    results={}
    for mode in ("prefix_turn","prefix_direct","causal_turn","physical_turn","arc_turn"):
        rule=Rules(root,mode)
        output={}
        for condition in ("natural","stationary_sensors_advancing_time","identical_sensors_identical_timestamp"):
            z,q,t,g,p=batch
            if condition!="natural":
                z=z[:,-1:].expand_as(z);q=q[:,-1:].expand_as(q)
            if condition.startswith("identical"):t=t[:,-1:].expand_as(t)
            numbers=[];path_jumps=[]
            for net,_ in rule.models:
                v=[];a=[]
                for i in range(0,len(g),4):
                    sl=slice(i,i+4);args=[x[sl] for x in (z,q,t,g,p)]
                    _,b,_,_,_=net(*args);_,path,_=net.encode(*args)
                    v.extend(b.tolist());a.extend((path[:,-1]-path[:,-2]).norm(dim=-1).tolist())
                numbers.extend(v);path_jumps.extend(a)
            output[condition]=dict(n=len(numbers),median_bend=float(np.median(numbers)),max_bend=float(np.max(numbers)),
                median_last_difference=float(np.median(path_jumps)),max_last_difference=float(np.max(path_jumps)))
        results[mode]=output
        del rule
    (root/"alias_check.json").write_text(json.dumps(dict(cases=len(cases),scope="Exact source-native mid-trajectory camera, robot feedback, command and time replicated across all 16 slots; compare natural and advancing-clock conditions. Each archived seed evaluated separately.",results=results),indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))

