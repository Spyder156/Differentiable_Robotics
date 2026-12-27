"""Locate the first differing camera decision in the frozen reaching confirmation."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from confirm_reach_report import cluster_weights, estimator, sha, write


def inspect(folder):
    plan=json.loads((folder/'protocol.json').read_text())
    lock=json.loads((folder/'native_lock.json').read_text())
    rows=[]
    for case in plan['cases']:
        for goal in range(2):
            key=f"{case['key']}_g{goal}"
            packet=folder/'scenes'/f'{key}.npz'
            assert sha(packet)==lock['files'][packet.name]
            with np.load(packet,allow_pickle=False) as f:
                assert f['arms'].tolist()==['dino','inertia','replay']
                commands=f['choices'][:2]
                different=np.flatnonzero(commands[0]!=commands[1])
                shared=int(different[0]) if len(different) else 4
                trace=f['q'][:2]
                rgb=f['rgb']
                assert np.array_equal(trace[0,:8*shared],trace[1,:8*shared])
                assert np.array_equal(rgb[0,:shared],rgb[1,:shared])
                target=f['reference_q'][-1,:3].astype(float)
                distance=np.linalg.norm(trace[:,7::8,:3].astype(float)-target,axis=-1)*1000
                gap=distance[0]-distance[1]
                rows.append(dict(key=key,task=case['task'],shared_commands=shared,
                                 after_first_difference_mm=float(gap[shared]) if shared<4 else None,
                                 dino_mm=distance[0].tolist(),inertia_mm=distance[1].tolist()))
    weights,_,_,_=cluster_weights([r['task'] for r in rows])
    dino=np.array([r['dino_mm'] for r in rows])
    inertia=np.array([r['inertia_mm'] for r in rows])
    different=np.array([r['shared_commands']<4 for r in rows])
    immediate=np.array([r['after_first_difference_mm'] or 0 for r in rows])
    final=json.loads((folder/'results.json').read_text())
    assert len(rows)==156 and np.isclose((dino-inertia)[:,-1].mean(),-final['paired']['final']['task_weighted_mean'])
    cases=Counter(r['shared_commands'] for r in rows)
    out=dict(scope='Exploratory localization after the registered endpoint test. Distances are in mm. Positive gaps favor INERTIA.',
             source_lock=sha(folder/'native_lock.json'),shared_prefix_histogram=cases,
             decisions=dict(dino_mm=dino.mean(0).tolist(),inertia_mm=inertia.mean(0).tolist(),
                            gap_mm=(dino-inertia).mean(0).tolist(),pointwise_task_intervals_mm=estimator(dino-inertia,weights)),
             after_first_difference=dict(requests=int(different.sum()),
                 closer_inertia=int(sum(immediate[different]>0)),closer_dino=int(sum(immediate[different]<0)),
                 mean_gap_mm=float(immediate[different].mean()),task_interval_mm=estimator(immediate[different],weights[:,different])),
             rows=rows)
    write(folder/'decisions.json',out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('confirmation_folder',type=Path)
    inspect(p.parse_args().confirmation_folder)
