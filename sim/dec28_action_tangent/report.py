"""Report new-control transfer, continuous gradient proposals, and their physical outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np


def save(p,d):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(d,indent=1,allow_nan=False));tmp.replace(p)


def estimate(x):
    x=np.asarray(x);draw=np.random.default_rng(1227).integers(len(x),size=(12000,len(x)))
    return dict(mean=float(x.mean()),interval=np.quantile(x[draw].mean(1),[.025,.975]).tolist(),task_means=x.tolist())


def per_task(rows,metric):
    tasks=sorted({(r['suite'],r['task']) for r in rows},key=str)
    return np.array([np.mean([r[metric] for r in rows if (r['suite'],r['task'])==k]) for k in tasks])


def run(root):
    files=list((root/'results').glob('*.json'));dest=root/'numerical_summary.json'
    if len(files)!=7:return
    if not dest.is_file():
        allfit=[json.loads(p.read_text()) for p in files];models={};contrast={}
        for name in ('raw','guarded_straight','guarded_prediction'):
            fits=[r for r in allfit if r['model']==name]
            if len(fits)!=(1 if name=='raw' else 3):raise ValueError(name)
            estimates={}
            for key,metrics in fits[0]['methods'].items():
                estimates[key]={m:estimate(np.mean([r['methods'][key][m]['per_task'] for r in fits],axis=0)) for m in metrics}
            c={}
            for a,b in [('action_local','euclidean_local'),('action_local','action_inverse'),('action_privileged','action_local'),('action_local','uniform')]:
                c[a+'_minus_'+b]={k:estimate(np.array(estimates[a][k]['task_means'])-estimates[b][k]['task_means']) for k in ('exact','correct_direction','mean_tip_error_mm')}
            models[name]=estimates;contrast[name]=c
        save(dest,dict(starts=66,tasks=22,real_branches=1386,novel_planar_controls=16,models=models,contrasts=contrast))
    grad=root/'gradient_summary.json';files=sorted((root/'gradients').glob('*.json'))
    if len(files)==9 and not grad.is_file():
        fits=[json.loads(p.read_text()) for p in files];out={}
        for f in fits:
            rows=[]
            for r in f['rows']:
                xy=np.asarray(r['goal_commands']);g=np.asarray(r['gradient']);search=np.asarray(r['search'])
                rows.append(dict(suite=r['suite'],task=r['task'],enumeration=np.mean(np.array(r['enumerated'])==np.arange(16)),
                      gradient_angle=float(np.mean(r['model_gradient_cos_target'])),gradient_physical=float(np.mean(r['model_cos_physical_gradient'])),
                      true_gradient_angle=float(np.mean(r['physical_gradient_cos_target'])),gradient_cmd=np.linalg.norm(g-xy,axis=1).mean(),
                      search_cmd=np.linalg.norm(search-xy,axis=1).mean(),model_loss_gradient=np.mean(r['modeled_loss_gradient']),model_loss_search=np.mean(r['modeled_loss_search'])))
            out.setdefault(f['method'],[]).append({k:per_task(rows,k) for k in rows[0] if k not in ('suite','task')})
        out={n:{m:estimate(np.mean([r[m] for r in fits],axis=0)) for m in fits[0]} for n,fits in out.items()}
        save(grad,dict(measured_starts=66,goal_images=1056,models=out))
    physical=root/'gradient_native_summary.json'
    if not (root/'gradient_native.complete').is_file() or physical.is_file():return
    rows={}
    for p in sorted((root/'gradient_native').glob('*.npz')):
        with np.load(p) as f:
            assert (f['error_mm'][:,2]==0).all()
            errors=f['error_mm']
            r=dict(suite=str(f['suite']),task=int(f['task']),gradient_mm=float(errors[:,0].mean()),search_mm=float(errors[:,1].mean()),
                   gradient_within3=float((errors[:,0]<=3).mean()),search_within3=float((errors[:,1]<=3).mean()),hold_mm=float(f['hold_mm'].mean()),initial_mm=float(f['initial_mm'].mean()))
            rows.setdefault(str(f['planner']),[]).append(r)
    assert len(rows)==3 and all(len(r)==66 for r in rows.values())
    d={m:{k:estimate(per_task(rs,k)) for k in rs[0] if k not in ('suite','task')} for m,rs in rows.items()}
    primary={}
    for m,rs in rows.items():
        primary[m]={c:estimate(per_task(rs,'gradient_mm')-per_task(rs,c)) for c in ('search_mm','hold_mm')}
    primary['straight_gradient_minus_predictive_gradient']=estimate(per_task(rows['guarded_straight'],'gradient_mm')-per_task(rows['guarded_prediction'],'gradient_mm'))
    save(physical,dict(independent_states=66,tasks=22,goals=132,methods=d,paired=primary,physical_candidate_runs=792,exact_reference_replays=396))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
