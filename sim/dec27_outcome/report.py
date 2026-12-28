"""Trial-level sign, neutral signed-scale error and forecast before first object lift."""
import json
from pathlib import Path
import sys
import numpy as np
root=Path(sys.argv[1])
result={}
for p in sorted(root.glob('*_chronology.npz')):
    with np.load(p) as f:
        m,s,h=f['meta'],f['score'],f['height'];y=[];missing=[]
        for i,(g,r,sc,goal) in enumerate(m):
            blocks=[]
            for j in (44,len(h[i])-1):
                target,other=h[i,j,goal],h[i,j,1-goal]
                if max(target,other)>.04 and min(target,other)<=.04:
                    blocks.append(bool(s[i,j-8]*(target-other)>0))
                else:missing.append(abs(float(s[i,j-8])))
            if blocks:y.append(np.mean(blocks))
        result[p.name.removesuffix('_chronology.npz')]=dict(n_unique_histories=len(m)//2,n_single_goal_examples_with_lift=len(y),mean_within_episode_signed_accuracy=float(np.mean(y)),neutral_attempt_checkpoints=len(missing),mean_abs_turn_when_neither_lifts=float(np.mean(missing)))
(root/'single_trial.json').write_text(json.dumps(result,indent=2))
