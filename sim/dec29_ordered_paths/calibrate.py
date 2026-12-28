"""Shared feedback gain selected with physical source-validation trajectories only."""
from pathlib import Path
import json,sys
import numpy as np
from protocol import sha,save

def run(root):
    spec=json.loads((root/'protocol.json').read_text());frozen=json.loads((root/'models/fit.json').read_text());values={};checks={}
    for r in spec['cases']:
        if r['split']!='validation':continue
        p=root/'validation'/(r['key']+'.npz')
        with np.load(p)as z,np.load(root/'native_source'/(r['key']+'.npz'))as orig:
            assert np.array_equal(z['goal_q'],orig['q']) and np.array_equal(z['goal_rgb'],orig['rgb']) and np.array_equal(z['goal_end'],orig['end'])
            assert str(z['fit'])==sha(root/'models/fit.json')
            methods=z['methods'].tolist();xyz=z['q'][:,:,:, :3];ref=z['goal_q'][:,None,:,:3]
            rmse=1000*np.sqrt(np.square(xyz-ref).sum(-1).mean(-1));checks[r['key']]=sha(p)
            for i,n in enumerate(methods):values.setdefault(n,[]).extend(rmse[:,i].tolist())
    scores={name:float(np.mean(v))for name,v in values.items()}
    gains=sorted({float(n.split('@')[1])for n in scores});average={g:float(np.mean([v for n,v in scores.items()if float(n.split('@')[1])==g])) for g in gains}
    chosen=min(gains,key=lambda g:average[g])
    o=dict(gain=chosen,fit=sha(root/'models/fit.json'),protocol=sha(root/'protocol.json'),interventions=sha(root/'interventions.json'),source_validation_controller_hand_rmse=scores,source_validation_mean_over_three_identical_architectures=average,validation_packets=checks,rule='Choose one feedback gain among 0,.18,.30,.48 minimizing mean every-tick hand RMSE equally across both desired orders, all 15 held-out source starts and three architectures. The same gain is deployed for all three readers and interventions.')
    save(root/'selection.json',o)
if __name__=='__main__':run(Path(sys.argv[1]))
