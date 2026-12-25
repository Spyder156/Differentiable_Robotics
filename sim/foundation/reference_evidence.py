"""Verify the upstream five-control reference against every original clock on shared histories."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from donor_prefix import inspect


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    root=a.root;ext=root/'reference5';base=json.loads((root/'protocol.json').read_text())
    checks=[];tasks=defaultdict(list);timing=[];dis=[]
    for i,wave in enumerate(base['waves'],1):
        for suite,task,init in wave:
            key=f'{suite}_t{task:02d}_i{init:02d}'
            five=ext/'native'/f'wave{i}'/(key+'.npz');ref=json.loads(five.with_suffix('.json').read_text())
            timing.append((ref['seconds'],ref['steps']))
            for arm in base['conditions']:
                orig=root/'native'/f'wave{i}'/arm/(key+'.npz');r=inspect(orig,five,arm)
                checks.append(r)
                if arm=='geometry':
                    g=json.loads(orig.with_suffix('.json').read_text())
                    delta=int(g['success'])-int(ref['success']);tasks[(suite,task)].append(delta)
                    if delta:dis.append(dict(spec=[suite,task,init],instruction=ref['instruction'],direction=delta))
    if len(checks)!=160:raise ValueError('The physical reference is incomplete')
    bad=[(c['spec'],c['reference']) for c in checks if not c['full_initial_sim_identical'] or
         not c['full_initial_camera_proprio_identical'] or any(q['different'] for q in c['checks'].values())]
    diffs=np.array([np.mean(ds) for ds in tasks.values()])
    draws=np.random.default_rng(19258).choice(diffs,(20000,len(diffs))).mean(1)
    report=dict(verified_comparisons=len(checks),prefix_failures=bad,pre_disagreement_applied_controls=sum(c['first_different_clock_or_end'] for c in checks),
        measured_state_vectors=sum(c['observed_state_count'] for c in checks),
        shared_full_plans=sum(len(c['shared_query_steps']) for c in checks),sampled_camera_pairs=sum(len(c['camera_steps']) for c in checks),
        active_wall_ms_per_control=1000*sum(r[0] for r in timing)/sum(r[1] for r in timing),
        geometry_minus_five=dict(success_difference=float(diffs.mean()),task_bootstrap_ci=np.quantile(draws,[.025,.975]).tolist(),discordant=dis),
        all_comparisons=checks)
    tmp=ext/'prefix_audit.part';tmp.write_text(json.dumps(report,indent=2));tmp.replace(ext/'prefix_audit.json')
    print(json.dumps({k:v for k,v in report.items() if k!='all_comparisons'}))


if __name__=='__main__':main()
