"""Preregister a possible final study of plan completion versus a fixed wall-time requery."""
import argparse
import hashlib
import json
from pathlib import Path
from study import ROOT,record,digest

OUT=ROOT/'phase_preserving';ARMS=('normal_grid','slow_grid','normal_late','slow_late')

def register():
    roster=[]
    tasks=[(s,n)for n in (0,3,6,7,8,9)for s in ('spatial','object','goal')]+[('10',n)for n in range(10)]
    # Interleave suites, difficulties and layout waves so any resource-limited complete block is interpretable.
    tasks=sorted(tasks,key=lambda st:hashlib.sha256(('queue completion order '+str(st)).encode()).digest())
    for suite,task in tasks:
        for layout in (29,44):
            scene=f'{suite}_t{task:02d}_i{layout:02d}'
            val=hashlib.sha256(('queue completion onset '+scene).encode()).digest()[0]
            roster.append(dict(id=scene,scene=scene,suite=suite,task=task,layout=layout,seek=24+val%60,stratum='uniform',split='confirmation',
                exposure='long_unseen'if suite=='10'else'fork_unseen'if task>=6 else'fork_familiar'))
    record(OUT/'roster.json',roster,True)
    record(OUT/'protocol.json',dict(roster=digest(OUT/'roster.json'),prior=digest(ROOT/'registration.json'),arms=list(ARMS),
          admission='Conditional on both existing primary and jaw factorial completion plus fresh confirmation of available original-A simulation capacity. Maximum 56 starts, four genuine terminal rollouts each; two new layouts, fixed task hash order, one complete four-way case at a time. Report all eligible, early termination and realized coverage if limited.',
          sequence='At first nominal age3..5 at or after fixed seek, apply normal or four half-speed controls; then resume +1. Independently keep first regularly due query at Q or delay it by two physical controls to Q+2. All future queries revert to the original wall calendar. For a reached decision on a surviving tape, slow+late consumes the same original plan progress (10) that normal+grid would have reached immediately before its query. Normal+late and slow+grid isolate the two components. No extra elective query in a complete comparison window; early termination can change total calls.',
          scientific_test='On exact common physical/sensor/plan/command prefixes, compute all four goals, paired gains/losses and paid query rates; compare slow minus normal at each query schedule, and the difference between those paired contrasts. Task-cluster 95% bootstrap. All arms share the mature motor and robot/vision inputs; no tuning after enrollment.',
          fresh='Layouts29/44 excluded from this care-fork study’s training, validation, primary, jaw factor and pacing endpoints. Earlier unrelated project exposure is not ruled out.',
          source_code=digest(Path(__file__))),True)
    return roster

if __name__=='__main__':register()
