"""Pair held check-ins with five motor fits, preserving the post-discovery split."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def digest_panel(folder,expected):
    files=sorted(folder.glob('*.json'))
    if len(files)!=expected:return None
    trials=defaultdict(dict);reset={}
    for path in files:
        r=json.loads(path.read_text());s=(r['suite'],r['task'],r['init'])
        current=(r['initial'],r['camera'])
        if reset.setdefault(s,current)!=current:raise ValueError(('Start mismatch',s))
        if list(range(0,r['ticks'],8))!=r['cut']:raise ValueError(('Different high-level clock',s))
        k=s+(r['seed'],)
        if k in trials[r['kind']]:raise ValueError(('Duplicate trial',k))
        trials[r['kind']][k]=int(r['success'])
    keys=sorted(trials['native']);assert set(trials)=={'native','fixed','whitened'} and all(sorted(v)==keys for v in trials.values())
    groups=sorted({k[:2] for k in keys});seeds=sorted({k[-1] for k in keys})
    scores={m:np.array([v[k] for k in keys]) for m,v in trials.items()}
    rates={m:dict(success=int(v.sum()),n=len(v),per_seed={s:int(v[[k[-1]==s for k in keys]].sum()) for s in seeds}) for m,v in scores.items()}
    contrast={}
    for a,b in [('native','whitened'),('native','fixed'),('fixed','whitened')]:
        delta=scores[a]-scores[b]
        tasks=[delta[[k[:2]==t for k in keys]].mean() for t in groups];boot=np.random.default_rng(78251).integers(len(tasks),size=(12000,len(tasks)))
        contrast[a+'_minus_'+b]=dict(difference=float(delta.mean()),interval=np.quantile(np.array(tasks)[boot].mean(1),[.025,.975]).tolist(),
           a_only=int((delta>0).sum()),b_only=int((delta<0).sum()),per_task={f'{s}_{i}':float(v) for (s,i),v in zip(groups,tasks)})
    return dict(unique_initial_states=len(reset),task_ids=len(groups),rates=rates,contrast=contrast)


def credit(root):
    folder=root/'credit';files=sorted(folder.glob('*.json'))
    if len(files)!=24:return None
    result={}
    for scope in ('validation','unseen'):
        for fit in ('native','whitened'):
            for route in ('native','whitened'):
                allrows=[json.loads((folder/f'{scope}_{fit}_{route}_{seed}.json').read_text()) for seed in (11,22,33)]
                fields=['expected_boundary_event_fraction','phase_matched_other_episode','arm_mae_near','arm_mae_far','gripper_accuracy_near','gripper_accuracy_far']
                # Only comparable tasks with multiple whole episodes enter the phase null.
                rows=[[r for r in it['tasks'] if r['phase_matched_other_episode'] is not None and r['event_ticks']>0] for it in allrows]
                s={k:float(np.mean([[r[k] for r in rs] for rs in rows])) for k in fields}
                result[f'{scope}_{fit}_{route}']=dict(windows=allrows[0]['windows'],total_transitions=allrows[0]['events'],eligible_tasks=len(rows[0]),means=s)
    return result


def run(root):
    dest=root/'summary.json';result={}
    for split,n in [('old',432),('new',288),('withheld',72)]:
        d=digest_panel(root/split,n)
        if d:result[split]=d
    diag=credit(root)
    if diag:result['credit']=diag
    if not result:return
    tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(result,indent=1,allow_nan=False));tmp.replace(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
