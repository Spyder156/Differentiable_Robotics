"""Pair bends at a command change with bends during repeated commands on identical goals."""
import argparse
import json
from pathlib import Path

import numpy as np

from confirm_reach_report import cluster_weights,estimator,write,sha


def report(root):
    out=root/'paired_camera';data=json.loads((out/'bends.json').read_text())
    curves={k:[] for k in ('physical hand','DINO','Original INERTIA','Prediction only','Prediction + straightening')}
    rows=data['rows']
    for r in rows:
        with np.load(root/'confirm_reach/scenes'/(r['key']+'.npz')) as trial:
            pos=np.concatenate([trial['q_start'][None,:3],trial['reference_q'][7::8,:3]])
            u=trial['reference_cmd'];assert u[0]==u[1] and u[2]==u[3] and u[1]!=u[2]
        # Use the same geometric definition in the physical hand coordinates.
        d=np.diff(pos.astype(float),axis=0);norm=np.linalg.norm(d,axis=1)
        geometry=np.degrees(np.arccos((np.sum(d[:-1]*d[1:],axis=1)/(norm[:-1]*norm[1:]).clip(1e-16)).clip(-1,1)))
        geometry[(norm[:-1]<1e-8)|(norm[1:]<1e-8)]=np.nan
        curves['physical hand'].append(geometry)
        for name,k in [('DINO','dino'),('Original INERTIA','inertia'),('Prediction only','prediction'),('Prediction + straightening','straight')]:
            keys=[k] if k in ('dino','inertia') else [f'{k}_{s}' for s in (11,22,33)]
            curves[name].append(np.nanmean(np.asarray([r['models'][m]['all'] for m in keys],float),0))
    weights=cluster_weights([r['task'] for r in rows])[0]
    results={};contrasts={}
    for k,values in curves.items():
        x=np.asarray(values);repeat=np.nanmean(x[:,[0,2]],1);switch=x[:,1]
        valid=np.isfinite(repeat)&np.isfinite(switch);v=switch-repeat
        contrasts[k]=v
        results[k]=dict(same=float(np.nanmean(repeat)),switch=float(np.nanmean(switch)),contrast=float(v[valid].mean()),
                        task_interval=estimator(v[valid],weights[:,valid]),paired=int(valid.sum()),
                        switch_looks_sharper=int(np.sum(v[valid]>0)))
    differences={}
    for a,b in [('Original INERTIA','DINO'),('Prediction + straightening','Prediction only')]:
        d=contrasts[a]-contrasts[b];valid=np.isfinite(d)
        differences[a+' minus '+b]=dict(degrees=float(d[valid].mean()),task_interval=estimator(d[valid],weights[:,valid]))
    write(out/'command_contrast.json',dict(scope='Descriptive comparison on the 156 identical goal-generating motions. Angles compare successive eight-control displacements. Fits are averaged within a goal.',measurements=results,paired_separation_differences=differences,source_angles=sha(out/'bends.json')))
    print(results,differences)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
