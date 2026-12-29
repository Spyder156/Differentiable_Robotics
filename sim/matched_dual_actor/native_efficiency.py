"""Post-hoc efficiency analysis on the full common set of 30 successful familiar instructions."""
import argparse
import json
from pathlib import Path

import numpy as np


def analyze(h):
    root=h/'matched_dual_actor';native=h/'matched_dual_native'
    registry=json.loads((root/'native_training_gain.json').read_text())
    rows=[x for x in registry['rows'] if x['case']['suite']!='10']
    assert len(rows)==30
    by={k:[] for k in ('direct','fixed','turn')}
    for m,result in by.items():
        for r in rows:
            p=native/'trials'/('mature_'+m+'_11')/(r['case']['id']+'.npz')
            with np.load(p) as f:
                assert f['success'] and r['results']['mature_'+m]['goal']==1
                q=f['q'];actions=f['a'];n=int(f['steps'])
                assert q.shape==(n,8) and len(actions)==n
                # The native recorder provides pre-action q each tick. Omit the final unrecorded displacement.
                result.append([n/20.,len(f['launch']),float(np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1).sum())])
    m={k:np.array(v) for k,v in by.items()};rng=np.random.default_rng(714)
    complete={'units':['time_to_native_goal_seconds','actual_plan_launches','measured_pre_action_ee_path_m'],
        'cohort':'Secondary after viewing primary successes. These are all 30 enrolled familiar instruction cases, all successful under all three mature policies, one initial state and one seed per task.',
        'means':{k:v.mean(0).tolist() for k,v in m.items()},'paired':{}}
    for a,b in [('direct','fixed'),('turn','fixed'),('turn','direct')]:
        d=m[a]-m[b];boot=d[rng.integers(30,size=(8000,30))].mean(1)
        complete['paired'][a+'_minus_'+b]={'mean':d.mean(0).tolist(),'median':np.median(d,axis=0).tolist(),
            'task_interval_95':np.quantile(boot,[.025,.975],axis=0).tolist(),'tasks_faster':int((d[:,0]<0).sum()),
            'tasks_slower':int((d[:,0]>0).sum())}
    (root/'native_efficiency.json').write_text(json.dumps(complete,indent=2)+'\n')
    print('means',complete['means']);print('turn vs fixed',complete['paired']['turn_minus_fixed'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('hdd',type=Path);analyze(p.parse_args().hdd)
