"""Apply a separately frozen secondary policy to the original physical forks."""
import argparse
from pathlib import Path

import numpy as np

from evaluate import checked_bit, choose, cluster_interval, digest, indexed, read_rows, write_json


def run(root, decisions, output, mode):
    new = indexed(read_rows(decisions))
    ledger = read_rows(root/'evaluation/lock/decisions.jsonl')
    primary = [r for r in ledger if r['mode']==mode and r['budget']==.5]
    ids = sorted(new)
    if set(ids)!={r['id'] for r in primary}:
        raise ValueError('Secondary ledger and primary prospective trial IDs differ')
    geometry = indexed(r for r in primary if r['policy']=='inertia_geometry_both')
    groups = np.array([geometry[i]['group'] for i in ids])
    if mode=='calibrated':
        choices = np.array([checked_bit(new[i]['replan']) for i in ids])
    else:
        scores = {i:float(new[i]['score']) for i in ids}
        if not np.isfinite(list(scores.values())).all():
            raise ValueError('Nonfinite secondary score')
        exact = choose(scores, (0., 0.), .5)['exact_budget']
        choices = np.array([exact[i] for i in ids])
    result = {}
    for executor,folder in [('reference','evaluation'),('static_camera','vision-target/evaluation'),('fresh_camera','fresh-vision/evaluation')]:
        file = root/folder/'analysis/paired_trials.jsonl'
        table = indexed(read_rows(file))
        if set(table)!=set(ids):
            raise ValueError('Missing native outcomes')
        cont = np.array([checked_bit(table[i]['continue_success']) for i in ids])
        retry = np.array([checked_bit(table[i]['replan_success']) for i in ids])
        value = retry-cont
        achieved = cont + value*choices
        vs = {}
        for policy in sorted({r['policy'] for r in primary}):
            baseline=indexed(r for r in primary if r['policy']==policy)
            base_choice=np.array([checked_bit(baseline[i]['replan']) for i in ids])
            vs[policy]=dict(choice_disagreements=int((choices!=base_choice).sum()),
                            gain=cluster_interval((choices-base_choice)*value,groups))
        result[executor]=dict(native_source_sha256=digest(file),successes=int(achieved.sum()),
                              benefit_captured=int(((choices==1)&(value==1)).sum()),
                              harm_incurred=int(((choices==1)&(value==-1)).sum()),comparison=vs)
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output, dict(mode=mode,trials=len(ids),calls=int(choices.sum()),policy_sha256=digest(decisions),
                           primary_ledger_sha256=digest(root/'evaluation/lock/decisions.jsonl'),executors=result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/workspace/aktok/grasp_branch'))
    p.add_argument('--decisions',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=('calibrated','exact_budget'),required=True)
    args=p.parse_args()
    run(args.root,args.decisions,args.out,args.mode)
