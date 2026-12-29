"""Measure the actual intervention size after a frozen, outcome-verified two-way fork is released."""
import argparse
import json
from pathlib import Path
import numpy as np


def characterize(branch_root, study):
    released=json.loads((branch_root/'outcomes.json').read_text())['goals']
    lock=json.loads((study/'decision_lock.json').read_text())
    assert (study/'native_results.json').is_file()
    rows=[]
    for case in lock['ids']:
        with np.load(branch_root/'branches'/(case+'_now.npz')) as a,np.load(branch_root/'branches'/(case+'_wait.npz')) as b:
            t=int(a['fork']);assert t==int(b['fork']) and t>=0
            x,y=a['a'],b['a'];assert np.array_equal(x[:t],y[:t])
            n=min(len(x),len(y),t+20)
            if n<=t:continue
            d=x[t:n]-y[t:n];assert int(a['goal'])==released[case]['now'] and int(b['goal'])==released[case]['wait']
            moving=np.flatnonzero(np.any(d!=0,axis=1))
            rows.append({'id':case,'prefix':t,'compared_commands':n-t,'first_difference_after_fork':int(moving[0]) if len(moving) else None,
                'applied_first_translation_l2':float(np.linalg.norm(d[0,:3])),
                'applied_mean_translation_l2':float(np.linalg.norm(d[:,:3],axis=1).mean()),
                'n_translation_changes':int(np.any(d[:,:3]!=0,axis=1).sum()),'any_gripper_difference':bool(np.any(d[:,6]!=0)),
                'phase':int(a['age']),'terminal_outcomes_differ':bool(a['goal']!=b['goal'])})
    def median(name):return float(np.median([r[name]for r in rows])) if rows else None
    summary={'strict_cases':len(rows),'any_command_changed':sum(r['first_difference_after_fork'] is not None for r in rows),
             'immediate_command_changed':sum(r['first_difference_after_fork']==0 for r in rows),
             'any_gripper_difference_within_horizon':sum(r['any_gripper_difference']for r in rows),
             'median_immediate_translation_l2_native_normalized_units':median('applied_first_translation_l2'),
             'median_mean_translation_l2_first20':median('applied_mean_translation_l2'),
             'outcomes_differ':sum(r['terminal_outcomes_differ']for r in rows),'rows':rows}
    (study/'action_effect.json').write_text(json.dumps(summary,indent=2)+'\n')
    print({k:v for k,v in summary.items()if k!='rows'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('branch_root',type=Path);p.add_argument('study',type=Path);a=p.parse_args();characterize(a.branch_root,a.study)
