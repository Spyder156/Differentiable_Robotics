"""Audit common action prefixes and measure discarded plans at genuine refreshes."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def inspect(data, totals, age_stats):
    cuts=data['cut_steps']
    plans=data['plans']
    actions=data['action']
    for j,t in enumerate(cuts):
        stop=cuts[j+1] if j+1<len(cuts) else len(actions)
        plan_slice = plans[j,:stop-t]
        if not np.array_equal(plan_slice, actions[t:stop]):
            raise ValueError(f'Native control differs from stored plan prefix of length {len(plan_slice)}')
        if not j: continue
        age=int(t-cuts[j-1])
        totals[age]+=1
        if age==10: continue
        earlier,now=plans[j-1,age],plans[j,0]
        age_stats[age].append([np.linalg.norm(earlier[:3]-now[:3]), np.linalg.norm(earlier[3:6]-now[3:6]),
                               float((earlier[6]>0)!=(now[6]>0))])


def summarize(root):
    groups=defaultdict(dict)
    for f in root.glob('native/wave*/*/*.json'):
        row=json.loads(f.read_text())
        groups[row['suite'],row['task'],row['init']][row['arm']]=f
    common=0
    stats=defaultdict(lambda:defaultdict(list))
    durations=defaultdict(lambda:defaultdict(int))
    divergence=[]
    for key,files in sorted(groups.items()):
        if len(files)!=5:continue
        common+=1
        starts={}; actions={}; seeds={}
        for arm,path in files.items():
            with np.load(path.with_suffix('.npz')) as data:
                inspect(data,durations[arm],stats[arm])
                starts[arm]=data['cut_steps'].tolist(); actions[arm]=data['action']; seeds[arm]=data['noise_seeds']
        for arm in files:
            a,b=seeds[arm],seeds['fixed8'];n=min(len(a),len(b))
            if not np.array_equal(a[:n],b[:n]):raise ValueError('Uncoupled query-ordinal noise')
            la,lb=starts[arm],starts['fixed8']
            limit=min(len(actions[arm]),len(actions['fixed8']))
            mismatch=[i for i in range(limit) if (i in la)!=(i in lb)]
            t=mismatch[0] if mismatch else limit
            if not np.array_equal(actions[arm][:t],actions['fixed8'][:t]):
                raise ValueError(f'Actions diverged before clocks on {key} {arm} through {t}')
            divergence.append(dict(suite=key[0],task=key[1],init=key[2],arm=arm,
                                   first_clock_disagreement=mismatch[0] if mismatch else None,exact_common_ticks=t))
    report=dict(paired_starts=common,realized_nonterminal_chunk_duration_counts=durations,
                first_clock_divergence=divergence,
                refresh_disagreement_by_preceding_duration={arm:{age:dict(n=len(values),
                    mean_xyz_command_l2=float(np.mean(values,axis=0)[0]),
                    mean_rotation_command_l2=float(np.mean(values,axis=0)[1]),
                    gripper_sign_changed_fraction=float(np.mean(values,axis=0)[2]))
                    for age,values in bins.items()} for arm,bins in stats.items()},
                interpretation='At genuine refreshes before the prior ten-action plan expires, compare its unexecuted next action to the new plan first action. New plan uses new visual evidence and new query-ordinal flow noise. Stratify by prior duration.')
    (root/'analysis').mkdir(exist_ok=True)
    path=root/'analysis/evidence.json'
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(report,indent=2));tmp.replace(path)
    print('Audited',common,'fully paired foundation starts')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    summarize(p.parse_args().root)
