"""Aggregate native event responses across model seeds with paired task-level intervals."""
import argparse
import json
from pathlib import Path
import numpy as np


def aggregate(root):
    src=json.loads((root/'physical/analysis/test.json').read_text());rows=src['scenes'];tasks=np.array([r['task'] for r in rows]);groups={k:[k] for k in ('raw_dino','ema_dino','inertia_v1c','relation_s11','raw192','ema025','ema_bandwidth_s11')};groups.update({k:[f'{k}_s{s}' for s in [11,22,33]] for k in ('joint','posterior','innovation')});by={};table={};truth=np.array([0,1,2,0,0,0,0]);physical={k:np.median([r['physical'][arm][key] for r in rows],axis=0).tolist() for k,arm,key in [('jaw_mm','close','jaw_mm'),('eef_mm','translate','ee_mm')]}
    for group,models in groups.items():
        ratios=np.mean([[[p for p in r['methods'][m]['ratio']] for r in rows] for m in models],axis=0);correct=np.array([[np.array(r['methods'][m]['class_pred'])==truth for r in rows] for m in models]).mean(0);acc=np.stack([correct[:,truth==y].mean(1) for y in range(3)],1);by[group]=np.stack([np.r_[np.median(ratios[tasks==t,:,2],axis=0),acc[tasks==t].mean()] for t in sorted(set(tasks))]);table[group]=dict(ratio_median=np.median(ratios,axis=0).tolist(),event_larger_rate=(ratios>1).mean(0).tolist(),balanced_accuracy=float(acc.mean()),class_accuracy=acc.mean(0).tolist(),seeds=len(models))
    deltas={}
    for left,right in [('joint','ema_bandwidth_s11'),('innovation','ema_bandwidth_s11'),('inertia_v1c','raw_dino'),('joint','raw_dino'),('joint','posterior')]:
        delta=by[left]-by[right];rng=np.random.default_rng(841);boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1);deltas[left+'_minus_'+right]=dict(measures=['jaw_ratio_t8','arm_ratio_t8','balanced_accuracy'],paired_macro=delta.mean(0).tolist(),cluster95=np.percentile(boot,[2.5,97.5],axis=0).T.tolist())
    out=dict(physical=physical,groups=len(set(tasks)),scenes=len(rows),ticks=[1,3,8],table=table,deltas=deltas);(root/'physical/analysis/summary.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);aggregate(p.parse_args().root)
