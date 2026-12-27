"""Pair physical trials by suite, task and native start, then resample task clusters."""
import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SUITES = ('spatial', 'object', 'goal', '10')
REP = ('dino', 'predictive', 'straight')
CLOCK = ('fixed', 'signed', 'direct')
SEEDS = (11, 22, 33)
PARTS = {
    'familiar': SUITES[:3],
    'heldout': ('10',),
    **{suite: (suite,) for suite in SUITES[:3]},
}


def read_trial(path,override=None):
    with np.load(path, allow_pickle=False) as f:
        n = int(f['steps'])
        suite, task, init = str(f['suite']), int(f['task']), int(f['init'])
        calls = f['calls']
        initial = str(f['reset']), str(f['camera'])
        applied, proposed = f['applied'], f['proposed']
        if not np.isfinite(applied).all() or len(calls) != len(set(calls)) or applied.shape != (n, 7):
            raise ValueError(f'Invalid commands or generation calls: {path}')
        pairs = calls[calls < 20 * (n // 20)].reshape(-1, 2)
        if len(pairs) != n // 20 or not np.array_equal(pairs[:, 0], np.arange(0, 20 * (n // 20), 20)):
            raise ValueError(f'Invalid full-block quota: {path}')
        phase = (pairs[:, 1] - pairs[:, 0]).tolist()
        if not all(6 <= pos <= 14 for pos in phase):
            raise ValueError(f'Unexpected refresh phase: {path}')
        expected = proposed.copy()
        if bool(f['stress']):
            if override is None:
                expected[26:32, 0] = .8 if (task + init) % 2 else -.8
            else:
                start,end,axis,value=override
                expected[start:end,axis]=value
        if not np.array_equal(expected, applied):
            raise ValueError(f'Unregistered actuation: {path}')
        extra={}
        if path.parent.parent.name in ('disturbance','follower','breakdown'):
            onset=override[0] if override else 26
            before=hashlib.sha256(np.ascontiguousarray(f['q'][:onset]).tobytes()+np.ascontiguousarray(proposed[:onset]).tobytes()).hexdigest()
            after=calls[calls>onset];extra=dict(prepulse=before,response_delay=int(after[0]-onset) if len(after) else None)
        return dict(**extra,suite=suite,task=task,init=init,seed=int(f['seed']),variant=str(f['variant']),
                    success=int(f['success']),steps=n,calls=len(calls),phase=phase,start=list(initial),
                    weight=str(f['actor']),clock=str(f['clock']),lock=str(f['policy_lock']),file=str(path))


def interval(diff, group_ids, repeats=2000):
    """Average fit seeds per physical start, then task-bootstrap within suite."""
    if not diff:
        return None
    values = defaultdict(lambda: defaultdict(list))
    for delta,(su, task) in zip(diff,group_ids):
        values[su][task].append(delta)
    if all(len(tasks)==1 for tasks in values.values()):
        return None
    rng = np.random.default_rng(112233)
    total = np.zeros(repeats)
    task_count = sum(len(tasks) for tasks in values.values())
    for tasks in values.values():
        means = np.array([np.mean(items) for items in tasks.values()])
        sampled = rng.choice(means,(repeats,len(means)),replace=True)
        total += sampled.sum(1) / task_count
    return [float(v) for v in np.quantile(total,[.025,.975])]


def summarize(rows):
    hits=sum(r['success'] for r in rows)
    steps=sum(r['steps'] for r in rows)
    calls=sum(r['calls'] for r in rows)
    return dict(success=hits,n=len(rows),steps=steps,calls=calls,
                calls_per100=100*calls/steps if steps else None,
                phase_hist=[sum(r['phase'].count(x) for r in rows) for x in range(6,15)])


def key(row):
    return tuple(row[k] for k in ('suite','task','init','seed'))


def contrast(first, second, expected, group):
    lhs={key(r):r for r in first if r['suite'] in PARTS[group]}
    rhs={key(r):r for r in second if r['suite'] in PARTS[group]}
    goal={k for k in expected if k[0] in PARTS[group]}
    valid=sorted(lhs.keys() & rhs.keys() & goal)
    if set(valid)!=goal:
        return dict(pairs=len(valid),planned=len(goal),complete=False)
    discrepant=[k for k in valid if lhs[k]['start']!=rhs[k]['start']]
    if discrepant:
        return dict(pairs=len(valid),planned=len(goal),complete=False,paths_complete=True,
                    initial_mismatches=discrepant,raw_first=sum(lhs[k]['success'] for k in valid),
                    raw_second=sum(rhs[k]['success'] for k in valid))
    delta=[lhs[k]['success']-rhs[k]['success'] for k in valid]
    tasks=sorted({k[:2] for k in valid})
    return dict(complete=True,pairs=len(valid),planned=len(goal),
                first=sum(lhs[k]['success'] for k in valid),second=sum(rhs[k]['success'] for k in valid),
                gains=delta.count(1),losses=delta.count(-1),difference=np.mean(delta),
                task_bootstrap_95=interval(delta,[k[:2] for k in valid]),
                by_seed={s:sum(d for k,d in zip(valid,delta) if k[3]==s) for s in sorted({k[3] for k in valid})},
                by_task={'/'.join(map(str,t)):[sum(lhs[k]['success'] for k in valid if k[:2]==t),sum(rhs[k]['success'] for k in valid if k[:2]==t)] for t in tasks})


def run(root):
    modes=defaultdict(list); individuals=[]; lockset={}
    for collection in ('test','disturbance','follower'):
        for path in sorted((root/'native'/collection).glob('*/*.npz')):
            row=read_trial(path)
            stage=path.parent.name.split('_')
            tag=stage[0]+'_'+stage[2]+('' if len(stage)==3 else '_'+stage[3])
            policy=path.parent.name
            if lockset.setdefault((collection,policy),row['lock'])!=row['lock']:
                raise ValueError(f'Changed policy source within {policy}')
            modes[collection,tag].append(row)
            individuals.append(dict(collection=collection,tag=tag,**{k:v for k,v in row.items() if k not in ('phase','file')}))
    expected={c:list(itertools.product(SUITES, tasks, inits, seeds)) for c,tasks,inits,seeds in [
        ('test',(0,2,5,8),(9,31),SEEDS),('disturbance',(0,),(18,43),SEEDS),('follower',(0,),(12,42),(11,22))]}
    contrasts=[]
    def compare(collection, a, b):
        result={g:contrast(modes[collection,a],modes[collection,b],expected[collection],g) for g in PARTS}
        contrasts.append(dict(collection=collection,first=a,second=b,results=result))
    for rep in REP:
        for a,b in [('signed','fixed'),('direct','fixed'),('signed','direct')]:
            compare('test',rep+'_'+a,rep+'_'+b)
            for stress in (0,1):
                compare('disturbance',f'{rep}_{a}_{stress}',f'{rep}_{b}_{stress}')
        for mode in CLOCK:
            compare('disturbance',f'{rep}_{mode}_1',f'{rep}_{mode}_0')
    for mode in CLOCK:
        for a,b in [('straight','predictive'),('predictive','dino'),('straight','dino')]:
            compare('test',f'{a}_{mode}',f'{b}_{mode}')
    for rep in ('dino','straight'):
        for mode in ('act','follower','zero'):
            compare('follower',f'{rep}_{mode}_1',f'{rep}_{mode}_0')
        for stress in (0,1):
            for a,b in [('follower','act'),('follower','zero')]:
                compare('follower',f'{rep}_{a}_{stress}',f'{rep}_{b}_{stress}')
    outcomes={}
    for (col,tag),rows in modes.items():
        if rows:
            outcomes[col+'/'+tag]={g:summarize([r for r in rows if r['suite'] in su]) for g,su in PARTS.items()}
    def receipts(folder):
        return {p.stem:json.loads(p.read_text()) for p in sorted((root/folder).glob('*.json'))}
    totals={c:sum(len(v) for (col,_),v in modes.items() if col==c) for c in expected}
    result=dict(counts=totals,planned={'test':864,'disturbance':432,'follower':192},actors=receipts('models'),
                followers=receipts('followers'),routers=receipts('routers'),episodic=receipts('episodic'),outcomes=outcomes,contrasts=contrasts,
                uncertainty='95% percentile interval over tasks sampled within suite, jointly retaining all native starts and fit seeds per sampled task. One-task-per-suite stress/follower panels have no across-task uncertainty.')
    from interaction import integrate as interactions
    interactions(result,modes,expected)
    from summary_transfer import integrate
    integrate(root,result,individuals)
    from recovery_audit import integrate as recovery
    recovery(root,result,individuals)
    from recovery_audit import causal_responses
    result['disturbance_responses']=causal_responses(individuals)
    dest=root/'audit';dest.mkdir(exist_ok=True)
    from ema_summary import integrate as ema_fit
    ema_fit(root,result,individuals,modes,expected)
    from joint_summary import integrate as joint_fits
    joint_fits(root,result,individuals)
    from reward_summary import integrate as terminal_fits
    terminal_fits(root,result,individuals)
    from findings import summarize as write_findings
    write_findings(root,result)
    from forks import run as control_prefixes
    result['same_weight_prefixes']=control_prefixes(root)
    for name,obj in [('summary.json',result),('trials.json',individuals)]:
        path=dest/name;temp=path.with_suffix('.part');temp.write_text(json.dumps(obj,indent=1));temp.replace(path)
    print(json.dumps(totals),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
