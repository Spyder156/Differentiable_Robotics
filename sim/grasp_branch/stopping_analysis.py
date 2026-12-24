"""Evaluate sealed secondary decisions on the reused 96-trial native timing cohort."""
import argparse
import json
from pathlib import Path

import numpy as np

from stopping import STEPS, digest, read_rows, score_current, tie_priority


def summary(diff, groups):
    rng = np.random.RandomState(772)
    group_means = np.array([diff[groups==g].mean() for g in sorted(set(groups))])
    draws = group_means[rng.randint(len(group_means),size=(10000,len(group_means)))].mean(axis=1)
    return [float(diff.mean()), *np.percentile(draws,[2.5,97.5]).tolist()]


def analyze(root,timing):
    reg = json.loads((root/'lock/freeze.json').read_text())
    if digest(root/'lock/choices.jsonl')!=reg['choices_sha256'] or digest(root/'lock/model.npz')!=reg['model_sha256']:
        raise ValueError('Stopping lock verification failed')
    physical = {(r['trial_id'],int(r['lift_step'])):r for r in read_rows(timing/'native_outcomes.jsonl')}
    native = {key:int(row['success']) for key,row in physical.items()}
    ids = sorted({i for i,t in native})
    groups = np.array([int(i[1:4]) for i in ids])
    arms = (0,*STEPS)
    if len(ids)!=96 or len(native)!=480 or len(set(groups))!=12:
        raise ValueError('Incomplete physical evaluation cohort')
    y = np.array([[native[i,t] for t in arms] for i in ids])
    ledgers = {}
    by_clock = {}
    for row in read_rows(root/'lock/choices.jsonl'):
        ledgers.setdefault(row['policy'],{})[row['trial_id']] = row['lift_step']
        if row['fixed_score'] is not None:
            by_clock.setdefault(row['policy'],[]).append((row['fixed_score'],tie_priority(row['trial_id']),row['trial_id']))
    # Cohort-wide equal-budget sensitivity analysis, separate from deployable validation thresholds.
    calls = sum(t>0 for t in ledgers['stopping'].values())
    for name, rows in by_clock.items():
        selected = {i for _,_,i in sorted(rows,reverse=True)[:calls]}
        clock = int(name.split('_')[1])
        ledgers[name+'_exact_test_budget'] = {i:clock if i in selected else 0 for i in ids}
    for row in read_rows(timing/'lock/decisions.jsonl'):
        if row['mode']=='sequential' and row['policy'] in ('inertia_geometry_both','inertia_value_both'):
            ledgers.setdefault('transferred_'+row['policy'],{})[row['trial_id']] = row['lift_step']
    ledgers['never'] = dict.fromkeys(ids,0)
    choices = {k:np.array([v[i] for i in ids]) for k,v in ledgers.items()}
    chosen = {k:np.array([native[i,t] for i,t in zip(ids,ts)]) for k,ts in choices.items()}
    stopping = chosen['stopping']
    picked = choices['stopping']>0
    # Verify serialized single-prefix inference agrees with the sealed matrix implementation.
    verified = 0
    with np.load(root/'lock/model.npz') as model:
        for trial in ids:
            decision = 0
            for stage, step in enumerate(STEPS):
                name = f'{trial}_t{step:02d}.npz'
                if score_current(model,stage,timing/'prefixes'/name,timing/'features'/name)>0:
                    decision = step
                    break
            if decision!=ledgers['stopping'][trial]:
                raise ValueError('Single-prefix inference diverged for '+trial)
            verified+=1
    stats = {}
    for name,ts in choices.items():
        z = chosen[name]
        time_counts = np.array([(ts==t).sum() for t in arms])
        sequential = name=='stopping' or name.startswith('transferred_')
        checks = np.array([STEPS.index(t)+1 if t else len(STEPS) for t in ts]) if sequential else np.full(len(ts),int(name!='never'))
        native_steps = [physical[i,t]['steps_from_closure'] for i,t in zip(ids,ts)]
        stats[name] = dict(successes=int(z.sum()),calls=int((ts>0).sum()),time_counts=time_counts.tolist(),
                           mean_postclosure_native_steps=float(np.mean(native_steps)),mean_gate_evaluations=float(checks.mean()),
                           stopping_minus_policy=summary(stopping-z,groups),
                           benefit_vs_random_matched_clock=summary(z-y@(time_counts/len(ids)),groups))
    matched = {str(t):summary(stopping-np.where(picked,y[:,j+1],y[:,0]),groups) for j,t in enumerate(STEPS)}
    train = np.array([json.loads(f.read_text())['rewards'] for f in sorted((root/'train_rewards').glob('*.json'))])
    result = dict(method='Nested initial-state cross-fitted backward induction',trials=len(ids),groups=len(set(groups)),
                  training_trials=len(train),training_native_branches=int(train.size),test_native_branches=int(y.size),
                  test_is_secondary_reuse=True,verified_causal_deployment=verified,price=reg['selected_price'],
                  val_calls=reg['calibration_calls'],train_clock_sensitive=int((np.ptp(train[:,1:],axis=1)>0).sum()),
                  test_clock_sensitive=int((np.ptp(y[:,1:],axis=1)>0).sum()),oracle=int(y.max(axis=1).sum()),
                  always_refresh_by_step={str(t):int(y[:,j+1].sum()) for j,t in enumerate(STEPS)},
                  best_selection_by_single_step={str(t):int(np.maximum(y[:,0],y[:,j+1]).sum()) for j,t in enumerate(STEPS)},
                  stats=stats,stopping_minus_same_ids_at_fixed_time=matched,freeze_sha256=digest(root/'lock/freeze.json'),
                  native_sha256=digest(timing/'native_outcomes.jsonl'))
    (root/'results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('timing',type=Path)
    a=p.parse_args();analyze(a.root,a.timing)
