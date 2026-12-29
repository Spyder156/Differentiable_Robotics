"""Measure changes from ACT requery at the same state and previously issued-plan age."""
import argparse
from pathlib import Path
import numpy as np
from common import read,save,digest,paired


def compute(root,split):
    source_path=root/'analysis/native_source_cases.json'
    source=read(source_path);target=source if split=='source' else read(root/'analysis/native_test_cases.json')
    out={}
    for arm,other in [('early_refresh','early_retry'),('late_refresh','late_retry')]:
        middle=float(np.median([r['plan'][arm]['arm_mae'] for r in source if r['plan'][arm] is not None]))
        groups={'all':target,'available':[r for r in target if r['plan'][arm] is not None]}
        groups['smaller_than_source_median']=[r for r in groups['available'] if r['plan'][arm]['arm_mae']<middle]
        groups['at_least_source_median']=[r for r in groups['available'] if r['plan'][arm]['arm_mae']>=middle]
        groups['gripper_sign_changed']=[r for r in groups['available'] if r['plan'][arm]['changed_gripper_signs']>0]
        groups['all_gripper_signs_retained']=[r for r in groups['available'] if r['plan'][arm]['changed_gripper_signs']==0]
        groups['unavailable']=[r for r in target if r['plan'][arm] is None]
        part={}
        for name,pool in groups.items():
            if not pool:part[name]=dict(n=0);continue
            tasks=[r['task'] for r in pool]
            def contrast(a,b,metric):
                return paired([metric(r['arms'][a]) for r in pool],[metric(r['arms'][b]) for r in pool],tasks)
            part[name]=dict(n=len(pool),refresh_vs_carry=contrast(arm,'carry',lambda a:a['success']),
                retry_vs_refresh=contrast(other,arm,lambda a:a['success']),refresh_vs_carry_lift=contrast(arm,'carry',lambda a:a['best_stage']==3))
        out[arm]=dict(source_median_arm_mae=middle,groups=part)
    save(root/f'analysis/plan_returns_{split}.json',dict(split=split,source_cases_sha=digest(source_path),opportunities=out))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('split',choices=['source','test']);a=p.parse_args();compute(a.root,a.split)
