"""Check matched physical evaluation, budget and nearest recorded initial latent scenes."""
import argparse
import json
from pathlib import Path

import numpy as np


def score(root):
    lock=json.loads((root/'native_lock.json').read_text())
    groups={}
    for start in (19,27,35,46):
        rows=[case for case in lock['cases'] if case[0]==start]
        if not all((root/'results'/f't{t:02d}_i{s:02d}_{m}.npz').is_file() for s,t,modes in rows for m in modes):
            continue
        results={};groups[str(start)]=dict(tasks=len(rows),arms=results)
        for s,t,modes in rows:
            signatures=set()
            for mode in modes:
                with np.load(root/'results'/f't{t:02d}_i{s:02d}_{mode}.npz') as z:
                    n=int(z['steps']);cuts=z['cuts']
                    if not (cuts[0]==0 and np.all(np.diff(cuts)>0) and cuts[-1]<n):
                        raise ValueError('Invalid clock')
                    if len(z['actions'])!=n or len(z['q'])!=n or len(z['scores'])!=n:
                        raise ValueError('Incomplete physical rollout')
                    for i in range(n//40):
                        cs=cuts[(cuts>=40*i)&(cuts<40*i+40)]
                        if len(cs)!=4 or cs[0]!=40*i:raise ValueError('Clock budget differs')
                    signatures.add(str(z['start_digest']))
                    r=results.setdefault(mode,dict(n=0,success=0,calls=0,steps=0,per_task={}))
                    r['n']+=1;r['steps']+=n;r['calls']+=len(cuts);r['success']+=int(z['success'])
                    r['per_task'][str(t)]=int(z['success'])
            if len(signatures)!=1:raise ValueError('Different starts under the paired conditions')
    tests=[section for start,section in groups.items() if start!='19']
    paired={}
    if tests:
        for other in ('free','fixed10','gripper'):
            by_task=[]
            for tid in range(10):
                by_task.append([study['arms']['geometry']['per_task'][str(tid)]-study['arms'][other]['per_task'][str(tid)] for study in tests])
            a=np.array(by_task);means=a.mean(1)
            draws=np.random.default_rng(251225).choice(means,(10000,len(means))).mean(1)
            paired['geometry_minus_'+other]=dict(mean=float(a.mean()),task_95=np.quantile(draws,[.025,.975]).tolist(),
                                                  wins=int((a>0).sum()),losses=int((a<0).sum()),ties=int((a==0).sum()))
    output=root/'summary.json';tmp=output.with_suffix('.part')
    tmp.write_text(json.dumps(dict(traces=len(list((root/'results').glob('*.npz'))),waves=groups,paired=paired),indent=2))
    tmp.replace(output)
    print('Complete native motor-transfer starts',list(groups))


def neighbor_audit(root,cache):
    # Report exactly what the converted data can establish without an official
    # mapping between demonstration indices and benchmark initial-state IDs.
    split=json.loads((root/'models/split.json').read_text())['splits']
    begins={}
    for name,items in split.items():
        for item in items:
            with np.load(cache/'episodes'/item['file']) as z:
                begins.setdefault((name,item['task']),[]).append((item['id'],z['z'][0].astype(float),z['q'][0].astype(float)))
    records={}
    for path in sorted((root/'results').glob('*_fixed10.npz')):
        with np.load(path) as z:
            task=int(z['task_id']);target=z['first_z'].astype(float);q=z['q'][0];matches={}
            for split in ('train','calibration','test'):
                items=begins[split,task]
                distances=[np.sqrt(np.mean((target-vec)**2)) for _,vec,_ in items]
                k=int(np.argmin(distances));episode,_,q0=items[k]
                matches[split]=dict(episode=episode,latent_rmse=float(distances[k]),initial_xyz_dist_m=float(np.linalg.norm(q0[:3]-q[:3])))
            records[path.stem]=matches
    (root/'initial_neighbors.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--demo-cache',type=Path)
    a=p.parse_args();score(a.root)
    if a.demo_cache:neighbor_audit(a.root,a.demo_cache)
