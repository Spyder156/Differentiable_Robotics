"""Report paired instruction-level estimates for the visual action-frame study."""
import argparse
import json
from pathlib import Path

import numpy as np


def task_means(rows, value):
    names=sorted({r['task'] for r in rows})
    return np.array([np.mean([value(r) for r in rows if r['task']==t and value(r) is not None]) for t in names])


def estimate(x, resamples):
    return dict(rate=float(x.mean()),interval=np.quantile(x[resamples].mean(axis=1),[.025,.975]).tolist(),per_task=x.tolist())


def run(folder):
    draws=np.random.default_rng(17079).integers(10,size=(10000,10))
    metrics={};contrasts={}
    for model in ('raw','guarded_prediction','guarded_straight','straight'):
        files=sorted(folder.glob(model+'_*.json'))
        if len(files)!=(1 if model=='raw' else 3):raise ValueError(f'Missing fits for {model}')
        series={}
        for file in files:
            fit=json.loads(file.read_text()); assert fit['model']==model
            for mode,rows in fit['results'].items():
                out={ 'planning':task_means(rows['goal'],lambda r:r['value'])}
                for view in rows['order'][0]['scores']:
                    for group in ('all','physical'):
                        out[view+'_'+group]=task_means(rows['order'],lambda r:r['scores'][view][group])
                for k,v in out.items():series.setdefault((mode,k),[]).append(v)
        avg={k:np.mean(v,axis=0) for k,v in series.items()}
        metrics[model]={mode:{k:estimate(avg[(m,k)],draws) for m,k in avg if m==mode} for mode in fit['results']}
        contrasts[model]={}
        for m,k,n,j in [('action_frame','planning','euclidean','planning'),('action_frame','signed_area_all','action_frame','absolute_area_all'),
                         ('action_frame','ordered_changes_all','action_frame','signed_area_all'),('action_frame','ordered_changes_all','action_frame','midpoint_only_all'),
                         ('action_frame','ordered_changes_all','euclidean','ordered_changes_all'),('action_frame','planning','shuffled_frame','planning')]:
            contrasts[model][f'{m}_{k}_minus_{n}_{j}']=estimate(avg[m,k]-avg[n,j],draws)
    comparison={}
    for metric in ('planning','ordered_changes_all','signed_area_all'):
        comparison[metric]=estimate(np.array(metrics['guarded_straight']['action_frame'][metric]['per_task'])-np.array(metrics['guarded_prediction']['action_frame'][metric]['per_task']),draws)
    result=dict(training_starts=240,validation_starts=60,goal_starts=30,order_starts=20,heldout_tasks=10,order_pairs_per_start=42,
                metrics=metrics,contrasts=contrasts,straight_minus_prediction=comparison)
    tmp=folder/'summary.part';tmp.write_text(json.dumps(result,indent=1,allow_nan=False));tmp.replace(folder/'summary.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);run(p.parse_args().folder)
