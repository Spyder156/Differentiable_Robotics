"""Score, preregister and evaluate a causal first-crossing plan-refresh policy."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

from evaluate import checked_bit, cluster_interval, cutoff, digest, indexed, prefix_features, read_rows, uniform, write_json, write_rows


STEPS=(1,3,5,8)
MODELS=('inertia_geometry_both','inertia_value_both','raw_geometry_both','raw_value_both')


def grouped(records):
    trials={}
    for key,r in records.items():
        if 'continue_success' in r or 'replan_success' in r:raise ValueError('Expected blind timing prefixes')
        trial,step=str(r['trial_id']),int(r['lift_step'])
        info=trials.setdefault(trial,{'group':str(r['group']),'ids':{}})
        if step in info['ids'] or str(r['group'])!=info['group']:raise ValueError(f'Invalid group or duplicated step in {trial}')
        info['ids'][step]=key
    if any(set(x['ids'])!=set(STEPS) for x in trials.values()):raise ValueError('Missing scheduled observation')
    return trials


def first_crossing(trial, sequence, threshold, steps):
    # Stopping time: the function returns as soon as the current score crosses.
    boundary,p=threshold
    for t in steps:
        v=sequence(t)
        if v>boundary or (v==boundary and uniform(trial,'timing_ties')<p):
            return t
    return 0


def run_scores(root):
    study=root/'timing'
    out=study/'scores';out.mkdir(exist_ok=True)
    for split in ('validation','test'):
        for method in MODELS:
            output=out/f'{method}_{split}.jsonl'
            if output.exists():continue
            subprocess.run([sys.executable,str(root/'policy_code/score.py'),'--model',str(root/'models'/f'{method}.pt'),
                            '--manifest',str(study/f'{split}.jsonl'),'--dataset',str(study),'--features',str(study/'features'),
                            '--out',str(output)],check=True)


def freeze(root,budget=.5):
    study=root/'timing';out=study/'lock';out.mkdir(exist_ok=True)
    if (out/'freeze.json').exists():raise FileExistsError('Timing decisions already sealed')
    trials={};banks={};hashes={}
    for split in ('validation','test'):
        records=indexed(read_rows(study/f'{split}.jsonl'))
        trials[split]=grouped(records)
        banks[split]={}
        for method in MODELS:
            path=study/'scores'/f'{method}_{split}.jsonl'
            score_rows=indexed(read_rows(path));hashes[path.name]=digest(path)
            if score_rows.keys()!=records.keys():raise ValueError(f'Incomplete score coverage {method}, {split}')
            banks[split][method]={k:float(r['score']) for k,r in score_rows.items()}
            if not np.isfinite(list(banks[split][method].values())).all():raise ValueError('Nonfinite scores')
        banks[split]['aperture'],_=prefix_features(records,study)
    cal,test=trials['validation'],trials['test']
    if len(cal)!=64 or len(test)!=96:raise ValueError('Incomplete prespecified cohort')
    if {r['group'] for r in cal.values()} & {r['group'] for r in test.values()}:raise ValueError('Scene group overlap')
    train_groups={str(r['group']) for r in read_rows(root/'dataset/train.jsonl')}
    if train_groups & {r['group'] for bank in trials.values() for r in bank.values()}:raise ValueError('Training scene overlap')
    if set(test)&set(cal):raise ValueError('Timing trial IDs overlap')
    ledger=[];thresholds={};val_geometry=None
    def put(trial,method,mode,step):
        ledger.append(dict(trial_id=trial,group=test[trial]['group'],policy=method,mode=mode,lift_step=int(step),replan=bool(step)))
    for method,cs in banks['validation'].items():
        ts=banks['test'][method]
        for name,landmarks in [('sequential',STEPS),('fixed5',(5,))]:
            # Estimate probability of at least one crossing per whole validation trajectory.
            endpoint={tid:max(cs[info['ids'][j]] for j in landmarks) for tid,info in cal.items()}
            rule=cutoff(endpoint,budget)
            thresholds[method+'_'+name]=list(rule)
            if name=='sequential' and method==MODELS[0]:
                val_geometry=[first_crossing(k,lambda t:cs[v['ids'][t]],rule,landmarks) for k,v in cal.items()]
            for tid,info in test.items():
                step=first_crossing(tid,lambda t:ts[info['ids'][t]],rule,landmarks)
                put(tid,method,name,step)
                if name=='sequential':
                    # Causal decision above, counterfactual action timing below. The latter is never called deployable.
                    put(tid,method,'same_ids_force5',5 if step else 0)
    assert val_geometry is not None
    # Exogenous decision and time are chosen before seeing any observation of the episode.
    for tid in test:
        choice=val_geometry[int(uniform(tid,'exogenous_timing')*len(val_geometry))]
        put(tid,'val_geometry_schedule','random_clock',choice)
        for fixed in (0,*STEPS):
            put(tid,f'constant_{fixed}','constant',fixed)
    native=[dict(trial_id=tid,lift_step=step,replan=bool(step)) for tid in sorted(test) for step in (0,*STEPS)]
    write_rows(out/'decisions.jsonl',ledger);write_rows(out/'native_actions.jsonl',native)
    write_json(out/'freeze.json',dict(frozen_utc=datetime.now(timezone.utc).isoformat(),fraction=budget,steps=list(STEPS),
        validation_trials=len(cal),test_trials=len(test),groups=sorted({r['group'] for r in test.values()}),
        code_sha256=digest(__file__),manifest_sha256={s:digest(study/f'{s}.jsonl') for s in trials},score_sha256=hashes,
        checkpoint_sha256={m:digest(root/'models'/f'{m}.pt') for m in MODELS},
        thresholds=thresholds,validation_exogenous_times=val_geometry,
        decisions_sha256=digest(out/'decisions.jsonl'),actions_sha256=digest(out/'native_actions.jsonl')))
    print(f'Frozen {len(ledger)} timing decisions on {len(test)} trials',flush=True)


def analyze(study,outcomes):
    reg=json.loads((study/'lock/freeze.json').read_text())
    if reg['decisions_sha256']!=digest(study/'lock/decisions.jsonl'):raise ValueError('Timing ledger changed')
    rows=read_rows(study/'lock/decisions.jsonl');record={}
    for row in read_rows(outcomes):
        k=(str(row['trial_id']),int(row['lift_step']))
        if k in record or bool(k[1])!=bool(row['replan']):raise ValueError(f'Ambiguous native action at {k}')
        if not row.get('verified_fork'):raise ValueError(f'Missing native state check at {k}')
        record[k]=checked_bit(row['success'])
    ids=sorted({r['trial_id'] for r in rows});groups={r['trial_id']:r['group'] for r in rows};g=np.array([groups[i] for i in ids])
    native_steps=(0,*STEPS)
    if set(record)!={(i,t) for i in ids for t in native_steps}:raise ValueError('Incomplete native timing evaluation')
    y=np.array([[record[k,t] for t in native_steps] for k in ids])
    c=y[:,0];oracle=y[:,1:].max(1);delta=oracle-c
    results=[];strategies={}
    for method,mode in sorted({(r['policy'],r['mode']) for r in rows}):
        by_id={r['trial_id']:r['lift_step'] for r in rows if (r['policy'],r['mode'])==(method,mode)}
        active=np.array([by_id[k] for k in ids])
        indices=np.array([native_steps.index(step) for step in active])
        chosen=y[np.arange(len(ids)),indices]
        strategies[method,mode]=chosen
        kept=active>0;k=int(kept.sum())
        matched5=np.where(kept,y[:,3],c) # native_steps index 3 is lift step 5
        time_freq=np.bincount(indices,minlength=5)/len(ids)
        random_expectation=y@time_freq
        results.append(dict(policy=method,mode=mode,calls=k,trials=len(ids),successes=int(chosen.sum()),
                    time_distribution={str(t):int((active==t).sum()) for t in native_steps},
                    oracle_at_calls=int(c.sum()+np.sort(delta)[::-1][:k].sum()),
                    gain_vs_continue=cluster_interval(chosen-c,g),gain_vs_same_ids_fixed5=cluster_interval(chosen-matched5,g),
                    gain_vs_same_clock_marginals=cluster_interval(chosen-random_expectation,g)))
    grouping=lambda key:strategies[key,'sequential']
    stats=dict(trials=len(ids),groups=len(np.unique(g)),never=int(c.sum()),best_unconstrained=int(np.maximum(oracle,c).sum()),
               would_benefit_somewhere=int((delta==1).sum()),
               refresh_time_changes_outcome=int((y[:,1:].min(1)!=oracle).sum()),results=results,
               geometry_minus_value=cluster_interval(grouping(MODELS[0])-grouping(MODELS[1]),g),
               geometry_minus_aperture=cluster_interval(grouping(MODELS[0])-grouping('aperture'),g),
               freeze_sha256=digest(study/'lock/freeze.json'),native_sha256=digest(outcomes))
    (study/'analysis').mkdir(exist_ok=True);write_json(study/'analysis/outcomes.json',stats)
    print('Timing native controls',stats['never'],stats['best_unconstrained'],'/',len(ids),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['score','freeze','analyze'])
    p.add_argument('--root',type=Path,default=Path('/workspace/aktok/grasp_branch'));p.add_argument('--outcomes',type=Path)
    a=p.parse_args()
    if a.stage=='score':run_scores(a.root)
    elif a.stage=='freeze':freeze(a.root)
    else:analyze(a.root/'timing',a.outcomes)
