"""Audit the first causal divergence of real return pairs with identical arm noise."""
import json
from pathlib import Path

import numpy as np

from clips import render


def clock_pair(first, second):
    keys=('calls','steps','q','applied','raw','arm_noise','success','camera','reset')
    with np.load(first) as a, np.load(second) as b:
        x,y=({k:f[k] for k in keys} for f in (a,b))
    horizon=min(int(x['steps']),int(y['steps']))
    cuts=[]
    for r in (x,y):
        flags=np.zeros(horizon,dtype=bool)
        flags[r['calls'][r['calls']<horizon]]=True
        cuts.append(flags)
    diff=np.flatnonzero(cuts[0]!=cuts[1]);fork=int(diff[0]) if len(diff) else None
    commands=horizon if fork is None else fork
    observations=min(commands+1,horizon)
    return dict(first=first.name,second=second.name,first_goal=bool(x['success']),second_goal=bool(y['success']),
        first_timing_difference=fork,common_controls=commands,arm_noise_exact=np.array_equal(x['arm_noise'][:horizon],y['arm_noise'][:horizon]),
        reset_exact=str(x['camera'])==str(y['camera']) and str(x['reset'])==str(y['reset']),
        applied_before_fork_exact=np.array_equal(x['applied'][:commands],y['applied'][:commands]),
        measured_state_through_fork_exact=np.array_equal(x['q'][:observations],y['q'][:observations]),
        unmixed_image_through_fork_exact=np.array_equal(x['raw'][:observations],y['raw'][:observations]))


def integrate(root,summary):
    for seed in (11,22):
        directory=root/'reward/source'/str(seed)
        if len(list(directory.glob('*.npz')))!=96:continue
        out=root/'reward'/f'clock_pairs_{seed}.json'
        if not out.exists():
            pairs=[]
            for first in sorted(directory.glob('*.npz')):
                stem,rep=first.stem.rsplit('_r',1)
                if int(rep)>1:continue
                second=directory/f'{stem}_r{int(rep)+2}.npz'
                pairs.append(clock_pair(first,second))
            def exact(r):
                return all(r[k] for k in ('arm_noise_exact','reset_exact','applied_before_fork_exact',
                    'measured_state_through_fork_exact','unmixed_image_through_fork_exact'))
            changed=[r for r in pairs if r['first_goal']!=r['second_goal']]
            examples=[r for r in changed if exact(r) and r['first_timing_difference'] is not None]
            clip=None
            if examples:
                chosen=examples[0]
                path=root/'figures/clips'/f'terminal_source_{seed}.gif';path.parent.mkdir(parents=True,exist_ok=True)
                render(directory/chosen['first'],directory/chosen['second'],path,'Clock draw A','Clock draw B')
                clip=dict(file=str(path.relative_to(root)),**chosen)
            receipt=dict(seed=seed,pairs=len(pairs),same_initial_state=sum(r['reset_exact'] for r in pairs),
                exact_prefix=sum(exact(r) for r in pairs),different_timing=sum(r['first_timing_difference'] is not None for r in pairs),
                different_goals=len(changed),exact_prefix_goal_forks=len(examples),clip=clip,rows=pairs)
            tmp=out.with_suffix('.part');tmp.write_text(json.dumps(receipt,indent=2));tmp.replace(out)
        receipt=json.loads(out.read_text())
        summary.setdefault('terminal_pair_audits',{})[str(seed)]={k:v for k,v in receipt.items() if k!='rows'}
