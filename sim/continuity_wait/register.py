"""Fix the evaluation cohort, primary contrast and physical resource budget."""
import json
from pathlib import Path

import numpy as np

ROOT=Path('/media/raghav/HardDrive1/ActionTokenisation')
OUT=ROOT/'continuity_wait'
NATIVE='LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate'
if __name__=='__main__':
    previous=json.loads((ROOT/'dec29_path_recovery/protocol.json').read_text())['cases']
    used={c['init'] for c in previous if c['task']==NATIVE}
    rng=np.random.default_rng(610193)
    bases=rng.permutation(sorted(set(range(50))-used))[:24]
    cases=[]
    for i,base in enumerate(bases):
        shift=rng.uniform(-.018,.018,4)
        for rep,(lo,hi) in enumerate(((0,.008),(.009,.035),(.035,.056),(.056,.085))):
            magnitude=rng.uniform(lo,hi)
            angle=rng.uniform(-np.pi,np.pi)
            cases.append(dict(key=f'confirm_g{i:02}_r{rep}',family='confirm',task=NATIVE,group=i,init=int(base),rep=rep,layout=shift.tolist(),
                              offset=(magnitude*np.array([np.cos(angle),np.sin(angle)])).tolist()))
    protocol=dict(cases=cases,train='240 archived source starts with all five measured returns, 30 source layouts',seeds=[11,22,33],test='96 new starts, 24 native initial files excluded from the earlier test, each with four separate grasp disturbances. Same official transfer instruction as previous study.',
        inputs='Causal projected INERTIA from exterior RGB (17 x 32), measured state (8), previous commanded controls (7). Source means only. No contact, success or future at inference.',
        arms=['never_raw_geometry','wait_raw_geometry','wait_ema_geometry','wait_adaptive_geometry','wait_raw_direct','wait_adaptive_direct'],
        primary='Adaptive continuity vs unconditional EMA in the same full-space geometry model and wait-aware training objective on native placements. Secondary: raw wait-aware vs raw never-relative advantage; adaptive geometry vs matched direct; all vs uniform tick 5 and source-best fixed time.',
        objective='Same Gate backbone for direct / geometry as previous study; 400 AdamW updates, batches of 24, same seeds. Geometric turns use all 64 mixed coordinates and 2016 signed coordinate-plane terms. All timing heads use regression on native counterfactual returns. Wait-aware heads compare immediate retry with realized placement after waiting under a source-fitted, group-out-of-fold causal suffix policy. Original comparison retrains same network on retry now versus never; uses identical MSE and updates. Deadline at +8, first positive expected advantage selects an earlier retry. Raw is unsmoothed encoder output, EMA alpha .25 on camera only, adaptive can restore a learned fraction of each patch innovation; proprio and motor history always current.',
        resource='Time-only primary: every start receives exactly one retry, same four opportunities. Secondary: identical preassigned hash-selected 48/96 attempts receive a retry, remainder continue, identically across all arms; measures timing alone. Historical direct/geometry/fixed with original 48-call selection protocol also scored separately. Pose-assisted shared motor.',
        metrics='Primary three-seed ensemble paired placement count; paired W/L, percentile 95% bootstrap by 24 native initial states; single seeds and time choice histograms. Controls by fixed delay, single-task ceiling, time-sensitive subset diagnostic only. No tuning on these outcomes. 96 cases are not 96 tasks.',
        research='Assess whether forced camera smoothing removes useful rapid evidence. Raw fallback is global model availability, not a grasp-specific rule. Compare geometrically identical arm readouts and matched direct.')
    f=OUT/'protocol.json'
    if f.exists():assert json.loads(f.read_text())==protocol
    else:f.write_text(json.dumps(protocol,indent=2))
