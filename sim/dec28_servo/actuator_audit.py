"""Independently check demonstrated reproducibility, actuator effects, and paired feedback interactions."""
from collections import defaultdict
from pathlib import Path
import json,sys
import numpy as np
from protocol import FAMILIES,save
from report import clustered,jaw
from adaptive_register import ARMS


def audit(root):
    spec=json.loads((root/'protocol.json').read_text());rows=json.loads((root/'physical_rows.json').read_text());lookup={(r['case'],r['family']):r for r in rows};paired=defaultdict(dict)
    for r in spec['cases']:paired[(r['suite'],r['task'],r['init'])][r['plant']]=r
    arms=(*ARMS,'local_conditional','local_permuted_conditional');oracle=arms.index('oracle');goals=[];first=[];qchecks=0;imagechecks=0;replayed=0
    for (suite,task,init),co in paired.items():
        normal=co['normal'];shift=co['anisotropic'];p=root/'native'
        with np.load(p/(normal['key']+'.npz')) as n,np.load(p/(shift['key']+'.npz')) as s:
            assert np.array_equal(n['start_receipt'],s['start_receipt']) and np.array_equal(n['q0'],s['q0'])
            for a in (n,s):
                assert np.array_equal(a['q'][:,oracle],a['goal_q']) and np.array_equal(a['rgb'][:,oracle],a['goal_rgb']) and np.array_equal(a['end_receipts'][:,oracle],a['goal_end_receipts']);replayed+=5
            nq,sq=n['goal_q'],s['goal_q'];q0=n['q0'];i=FAMILIES.index('close_reopen')
            assert normal['goal_sequences']['close_reopen'][:2]==[1,1] and shift['goal_sequences']['close_reopen'][:2]==[1,1]
            # The two actuator maps are identical on a command that has no translation. This is a negative physical control.
            assert np.array_equal(nq[i,:8],sq[i,:8]);assert np.array_equal(n['goal_rgb'][i,:3],s['goal_rgb'][i,:3]);qchecks+=8;imagechecks+=3
            c=normal['goal_sequences']['repeated'][0];axis=0 if c in (2,3) else 1;sign=1 if c in (2,4) else -1
            first.append(dict(suite=suite,task=task,init=init,axis='x' if axis==0 else 'y',nominal=float(sign*1000*(nq[0,3,axis]-q0[axis])),distorted=float(sign*1000*(sq[0,3,axis]-q0[axis]))))
            for i,fam in enumerate(FAMILIES):
                a=lookup[(normal['key'],fam)]['arms'];b=lookup[(shift['key'],fam)]['arms']
                d=dict(suite=suite,task=task,init=init,family=fam,actual_target_xyz_shift_mm=float(1000*np.linalg.norm(nq[i,-1,:3]-sq[i,-1,:3])),actual_target_jaw_shift_mm=float(1000*abs(jaw(nq[i,-1])-jaw(sq[i,-1]))))
                for k in ['local_conditional','local_online_half','local_online','local_permuted_conditional']:
                    for m in ['hit','ee_mm','jaw_mm']:
                        d[k+'_'+m]=(b[k][m]-b['local_static'][m])-(a[k][m]-a['local_static'][m])
                goals.append(d)
    summary={k:clustered([r[k] for r in goals],goals) for k in goals[0] if k not in ('suite','task','init','family')}
    differences={}
    for axis in ['x','y']:
        rr=[r for r in first if r['axis']==axis];z=np.array([[r['nominal'],r['distorted']] for r in rr]);differences[axis]=dict(histories=len(rr),mean_displacements_mm=z.mean(0).tolist(),median_paired_change_mm=float(np.median(z[:,1]-z[:,0])))
    save(root/'actuator_pairs.json',dict(physical_starts=len(paired),matched_goal_programs=len(goals),demonstrated_oracle_trajectories_reproduced=replayed,
             identical_close_only_native_ticks=qchecks,identical_close_only_reference_frames=imagechecks,first_repeated_command=first,first_command_summary=differences,
             paired_actuator_interactions=summary,interpretation='Each actuator has its own physically generated target for the same four-command demonstration. Differences in feedback benefit across plants compare these related reachable goals; they do not hold the exact final target coordinates fixed. The paired change is (policy minus static, distorted) minus (policy minus static, normal).'))


if __name__=='__main__':audit(Path(sys.argv[1]))
