"""Register two exact renewal decisions under a frozen, original INERTIA motor."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


def run(h):
    folder=h/'dec28_timing_tree';folder.mkdir(exist_ok=True)
    older=h/'dec28_straight/closed_reach';old=json.loads((older/'protocol.json').read_text())
    donor=json.loads((h/'dec28_straight/counterfactual/protocol.json').read_text())['rows']
    donors=sorted({r['donor'] for r in donor if r['split']=='train'})
    rng=np.random.default_rng(281229);cases=[]
    settings=[('train',[(s,i) for s in ('spatial','object','goal') for i in (0,2,5,7)],(17,36)),
              ('val',[(s,i) for s in ('spatial','object','goal') for i in (1,6)],(33,)),
              ('test',sorted({(c['suite'],c['task']) for c in old['cases']}),(8,45))]
    for split,tasks,inits in settings:
        for suite,task in tasks:
            for init in inits:
                for g in range(3):
                    first=int(rng.integers(8));second=(first+int(rng.choice([2,3,5,6])))%8
                    first_radius=int(rng.integers(2));second_radius=int(rng.integers(2))
                    cases.append(dict(split=split,suite=suite,task=task,init=init,goal=g,
                           key=f'{split}_{suite}_{task:02}_{init:02}_g{g}',donor=donors[int(rng.integers(len(donors)))],history=int(rng.integers(16,43)),
                           reference=[1+8*first_radius+first,1+8*second_radius+second],condition=('clean','early_gain','late_gain')[g],
                           gain=[1.,1.] if g==0 else rng.permutation([.55,1.45]).tolist()))
    spec=dict(cases=cases,commands_xy=old['commands_xy'],motor_bank_sha256=sha256((older/'bank.npz').read_bytes()).hexdigest(),
       motor='Frozen original FP32 INERTIA, source-whitened 17×32 camera and 16-neighbor source-calibrated action Jacobian. Only start image and goal image enter its motor. All methods use this same motor. An issued command persists until renewed. Goal is generated in the same native plant.',
       control='32 ticks, exactly four expensive motor calls. Renew at 0 and 16, once at 4 or 12, and once at 20 or 28. Fixed-eight comparator renews at 0,8,16,24. Every controller has the same opportunities to observe images and robot feedback. The cheap gate may read history at 0,2,4 after a block starts. Record image, measured robot state and the active issued command. The instruction to the controller is the goal image. The disposition of hidden gains is never supplied.',
       intervention='Balanced three conditions per task/init. Clean uses nominal actuation. The anisotropic xy gain is applied during ticks [2,8) and [18,24) in early_gain or [8,14) and [24,30) in late_gain. Order of gains independently assigned by seeded generator. This is a motor-goal surrogate for testing boundary learning, not a LIBERO language-task completion benchmark.',
       learning='Use 72 training and 18 validation goals on disjoint task IDs. Score direct vs signed tangent-plane gate with shared-capacity causal GRU. Minimize exact expected measured terminal hand error across four possible leaves; no boundary labels. Three fitted seeds, validation selects estimator checkpoint, ensemble probabilities choose chronological decisions. Comparisons include fixed eight, each of four predetermined renewal schedules, random expected leaf, perfect hindsight, source-optimal constant schedule, and swapped camera/goal diagnostic only if separately marked.',
       test='132 goal requests on 44 fresh task/initializations and 22 excluded instructions. Three separately initialized goals per task/initialization; source donors construct the approach prefix. Primary mean hand error mm, smaller is better. Secondary within 5mm. Pair across schedules/models on the same goal and resample whole task IDs for intervals. Freeze models before test collector starts. Directly replay selected trajectories on prespecified first 8 test records per learned rule, comparing exact physical fingerprint and actions.',
       registered_after='The four-cardinal and one-step off-grid INERTIA comparisons and open-loop option rollout were available before this registration. No timing-tree native outcomes existed.')
    file=folder/'protocol.json';raw=json.dumps(spec,indent=1,allow_nan=False)
    if file.exists() and file.read_text()!=raw:raise ValueError('Registered protocol differs')
    file.write_text(raw)
    for k in ('train','val','test','verify'): (folder/k).mkdir(exist_ok=True)
    print({k:sum(c['split']==k for c in cases) for k in ('train','val','test')})


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('hdd',type=Path);run(a.parse_args().hdd)
