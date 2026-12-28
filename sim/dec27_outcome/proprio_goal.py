"""Give the nonvisual control an explicit color cue as a stricter input ablation."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
import fit
import runpy
original=fit.batch

def conditioned(rows,mode,device):
    (x,y,hit),m=original(rows,mode.replace('_goal',''),device)
    goal=torch.as_tensor(m[:,3],device=device).float()[:,None,None].expand(-1,x.shape[1],-1)
    return (torch.cat((x,goal),dim=-1),y,hit),m

root=Path(sys.argv[1]);files=sorted((root/'inputs').glob('*.npz'))
data=[fit.read([f for f in files if lo<=int(f.stem[1:3])<hi]) for lo,hi in [(0,12),(30,34),(38,46)]]
fit.batch=conditioned;fit.MODES=('proprio_goal','width_goal')
out={}
for mode in fit.MODES:
    fit.train(root,mode,data[0],data[1],'cuda')
    out[mode]=fit.evaluate(root,mode,data[2],'cuda')
(root/'explicit_goal_controls.json').write_text(json.dumps(out,indent=2))
