"""Independently verify all motor predictions repeated at the beginning of the larger experiment."""
import argparse
import json
from pathlib import Path
import numpy as np


def check(study):
    small=study/'foundation_clock';large=study/'foundation_scale'
    names=[r['name'] for r in json.loads((small/'protocol.json').read_text())['windows'] if r['split'] in ('train','calibration')]
    if not all((large/'costs'/(name+'.npz')).is_file() for name in names):return
    identical=0;seeds=0;cost=0.;element=0.;plans=0
    for key in names:
        with np.load(small/'costs'/(key+'.npz')) as a,np.load(large/'costs'/(key+'.npz')) as b:
            seeds+=int(np.array_equal(a['noise_seeds'],b['noise_seeds']))
            offset=np.abs(a['plans']-b['plans']);plans+=len(offset);identical+=int((offset==0).all((1,2)).sum())
            element=max(element,float(offset.max()));cost=max(cost,float(np.abs(a['cost']-b['cost']).max()))
    if seeds!=len(names):raise ValueError('Different noise draws in shared cost windows')
    result=dict(windows=len(names),same_noise=seeds,motor_calls=plans,bit_identical_plans=identical,max_native_action_difference=element,max_normalized_cost_difference=cost)
    p=large/'shared_plan_parity.json';tmp=p.with_suffix('.part');tmp.write_text(json.dumps(result,indent=2));tmp.replace(p)
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);a=p.parse_args();check(a.study)
