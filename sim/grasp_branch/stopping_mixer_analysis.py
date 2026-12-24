"""Join independently sealed mixer stopping decisions with the five native branches."""
import argparse
import json
from pathlib import Path

import numpy as np
from stopping import STEPS,digest,read_rows
from stopping_analysis import summary


def compare(root,timing):
    lock=root/'learned_turn/lock'
    freeze=lock/'freeze.json'
    if not freeze.exists():
        raise FileNotFoundError('Independent mixer decisions must be locked before native lookup')
    registration=json.loads(freeze.read_text())
    if registration.get('choices_sha256',digest(lock/'choices.jsonl'))!=digest(lock/'choices.jsonl'):
        raise ValueError('Mismatch in mixer choice digest')
    ledgers={}
    for row in read_rows(lock/'choices.jsonl'):
        policy=row['policy']
        bucket=ledgers.setdefault(policy,{})
        if row['trial_id'] in bucket or int(row['lift_step']) not in (0,*STEPS):
            raise ValueError('Invalid or duplicated mixer decision')
        bucket[row['trial_id']]=int(row['lift_step'])
    ledgers['kernel_stopping']={r['trial_id']:r['lift_step'] for r in read_rows(root/'lock/choices.jsonl') if r['policy']=='stopping'}
    ids=sorted(ledgers['kernel_stopping'])
    if len(ids)!=96 or any(sorted(rows)!=ids for rows in ledgers.values()):
        raise ValueError('All registered methods must cover the same 96 trials')
    matrix={(r['trial_id'],r['lift_step']):int(r['success']) for r in read_rows(timing/'native_outcomes.jsonl')}
    arms=(0,*STEPS)
    observed=np.array([[matrix[i,t] for t in arms] for i in ids])
    groups=np.array([int(i[1:4]) for i in ids])
    success={};stats={}
    for name,rows in ledgers.items():
        ts=np.array([rows[i] for i in ids])
        z=np.array([matrix[i,t] for i,t in zip(ids,ts)])
        success[name]=z
        counts=np.array([(ts==t).sum() for t in arms])
        stats[name]=dict(successes=int(z.sum()),calls=int((ts>0).sum()),time_counts=counts.tolist(),
                         gain_vs_continue=summary(z-observed[:,0],groups),
                         gain_vs_same_ids_at_5=summary(z-np.where(ts>0,observed[:,3],observed[:,0]),groups),
                         gain_vs_clock_marginals=summary(z-observed@(counts/len(ids)),groups))
    pairs={a:{b:summary(za-zb,groups) for b,zb in success.items() if a!=b} for a,za in success.items()}
    result=dict(trials=len(ids),groups=len(set(groups)),secondary_reused_cohort=True,policies=stats,paired_gain=pairs,
                mixer_freeze_sha256=digest(freeze),choices_sha256=digest(lock/'choices.jsonl'),
                native_sha256=digest(timing/'native_outcomes.jsonl'))
    (root/'learned_turn/native_results.json').write_text(json.dumps(result,indent=2))
    print([(k,v['successes'],v['calls']) for k,v in stats.items()],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('timing',type=Path)
    args=parser.parse_args();compare(args.root,args.timing)
