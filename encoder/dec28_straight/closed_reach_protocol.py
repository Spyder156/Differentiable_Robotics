"""Register closed-loop goal-image reaching on independent native starts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from offgrid_jacobian import CARDINAL, source


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, obj):
    content=json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)
    if path.exists():
        if path.read_text()!=content:raise ValueError(f'Prior registration differs: {path}')
    else:
        tmp=path.with_suffix('.tmp');tmp.write_text(content);tmp.replace(path)


def register(root):
    out=root/'closed_reach';out.mkdir(exist_ok=True)
    src=json.loads((root/'counterfactual/protocol.json').read_text())['rows']
    train=[r for r in src if r['split']=='train']
    old=json.loads((root/'offgrid/fit_lock.json').read_text())
    assert len(train)==240 and len(old['validation_keys'])==60
    assert [r['key'] for r in train]==old['train_keys']
    bank={}
    with np.load(root/'runtime/projections.npz') as f:
        for enc,i in [('dino',0),('inertia',2)]:
            assert old['spec'][enc+'_white_euclidean_t8']['neighbors']==16
            scale=np.concatenate([np.linalg.norm(f['basis'+str(i)],axis=0),np.tile(np.linalg.norm(f['basis'+str(i+1)],axis=0),16)]).astype(np.float32)
            x,delta,_=source(root,train,enc,scale,'white')
            bank[enc+'_starts']=x.astype(np.float32)
            bank[enc+'_effects']=delta[:,CARDINAL,1].astype(np.float32)
    arrays=out/'bank.npz'
    if not arrays.exists():np.savez_compressed(arrays,**bank)
    with np.load(arrays) as f:
        for k,v in bank.items():assert np.array_equal(f[k],v)
    roster=sorted(json.loads((root.parent/'dec27_repr/design.json').read_text())['splits']['train'],key=lambda r:r['id'])
    previous=json.loads((root.parent/'dec28_clock/continuous/protocol.json').read_text())
    tasks=sorted({(r['suite'],r['task']) for r in previous['cases']})
    xy=[[0.,0.]]+previous['commands_xy'][5:]
    assert len(tasks)==22 and len(xy)==17
    rng=np.random.default_rng(720182)
    cases=[]
    for init in (14,39):
        for suite,task in tasks:
            donor=roster[int(rng.integers(len(roster)))];goals=[]
            for band1,band2 in [(0,0),(1,1),(0,1),(1,0)]:
                a=int(rng.integers(8));turn=int(rng.choice([-2,-1,1,2]));b=(a+turn)%8
                i=1+band1*8+a;j=1+band2*8+b
                goals.append([i,i,j,j])
            cases.append(dict(key=f'{suite}_t{task:02}_i{init:02}',suite=suite,task=task,init=init,donor=donor['file'],
                history_ticks=int(rng.integers(16,49)),goals=goals))
    freeze(out/'protocol.json',dict(cases=cases,commands_xy=xy,arms=['dino_feedback','inertia_feedback','dino_open','inertia_open','hold','replay'],
        primary='Final 3D hand-to-goal distance, millimetres, INERTIA feedback minus DINO feedback. Independent unit instruction; average over two starts and all four goals within each of 22 instructions. 95% percentile paired instruction bootstrap, 10000 resamples seed 594821. No omitted goals, corrections, or tasks.',
        secondary='Within each encoder compare four camera-informed choices to a frozen four-action rollout formed at the origin by integrating the initial local source tangent. Test initial and per-update error, trajectory error area, mm progress over hold, 3mm and 10mm hit rates, original intended amplitude bands, task subsets and frequency of command changes.',
        motor='Four decisions at ticks 0,8,16,24; each holds the chosen planar command for eight native controls. All arms share the bank of sixteen off-axis directions/radii (eight bearings, two radii .09,.27) plus hold. Underlying XY motor, rotation/height targets unchanged, fingers open. Library is not conditioned on demonstration labels.',
        target='Goal image obtained by 32 real native controls: two different bearings separated by 45 or 90 degrees, each held for 16 ticks. Four path length combinations small/small,large/large,small/large,large/small. Four iid source-history donors are not assumed: each physical start shares its fixed donor for all four goals.',
        input='Only exterior-camera RGB of goal and current scene reaches a closed-loop controller. The open controller sees start and goal, then integrates the initial frozen source model without additional real observations. The source bank contains only 240 native cardinal branches and prior 60 source calibration states. Use only mean hold effect and local first-order derivative; no goal coordinates, task labels, reference actions, simulator state or other target frames. Half-stored 17x32 projections from FP32 camera.',
        comparison='All controllers start from an independently reset native env with identical initial and post-prefix simulator fingerprints, color frame and measured pose. Replay is privileged exact native path and independently replayed to verify a reachable endpoint. Hold is a separately executed no-movement command. Pure image-goal planar reach; no language-task success claim.',
        previous='New start indices and donors. Same 22 held-out instructions as previous 66-state off-grid assay, which motivated this experiment. Neither test nor calibration uses any new target outcome.',
        bank=sha(arrays),prior_source_calibration=sha(root/'offgrid/fit_lock.json'),previous_test=sha(root/'offgrid/results.json'),
        target_rng=720182,source_code=sha(Path(__file__)),runtime=sha(Path(__file__).with_name('closed_reach.py')),frozen_camera=sha(Path(__file__).with_name('offgrid_stream.py'))))
    print(out/'protocol.json',sha(out/'protocol.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);register(p.parse_args().root)

