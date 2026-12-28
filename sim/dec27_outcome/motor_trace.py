"""Quantify what native motors actually did during unsuccessful rollouts."""
from pathlib import Path
import json,sys
import numpy as np
root=Path(sys.argv[1]);spec=json.loads((root/'lock.json').read_text());out={}
for name in spec['modes']:
    records=[]
    for s,t,n in spec['cases']:
        p=root/f'{s}_t{t:02}_i{n:02}_{name}.npz'
        if not p.exists():continue
        with np.load(p) as f:
            q=f['q'][:,:3];a=f['action'];grip=(a[:,6]>=0)
            records.append(dict(max_displacement_m=float(np.linalg.norm(q-q[:1],axis=1).max()),travelled_m=float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()),gripper_command_switches=int((grip[1:]!=grip[:-1]).sum()),arm_action_variation=float(np.abs(np.diff(a[:,:6],axis=0)).mean()),mean_arm_command=float(np.abs(a[:,:6]).mean())))
    if records:out[name]=dict(trajectories=len(records),median={k:float(np.median([r[k] for r in records]))for k in records[0]})
(root/'movement.json').write_text(json.dumps(out,indent=2))
