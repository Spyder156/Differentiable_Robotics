"""Retain cases with matching physics, cut-time observations and plans but raw render jitter."""
import json
from pathlib import Path
import numpy as np
from study import ROOT,ARMS,record,digest
from predict import METHODS
from report import performance

def classify(row):
    symptoms={k for differences in row['prefix_differences'].values()for k in differences}
    if row['fork']<0:return 'unreached'
    if not symptoms:return 'exact'
    if symptoms<= {'wrist_hash','front_hash'}:return 'raw_render_only'
    return 'other_mismatch'

def details(split,rows):
    count=0;at=0;camera_counts={'front_hash':0,'wrist_hash':0};cases=0
    for row in rows:
        if classify(row)!='raw_render_only':continue
        cases+=1;f=row['fork'];base=ROOT/split/'branches'
        with np.load(base/(row['id']+'_normal.npz'))as z:ref={k:z[k][:f+1]for k in camera_counts}
        for arm,symptoms in row['prefix_differences'].items():
            with np.load(base/(row['id']+'_'+arm+'.npz'))as z:
                for k in symptoms:
                    diff=ref[k]!=z[k][:f+1];count+=int(diff.sum());camera_counts[k]+=int(diff.sum());at+=int(diff[-1])
    return dict(cases=cases,case_branch_sensor_time_differences=count,at_decision=at,by_camera=camera_counts)

def run():
    sums={}
    for split in ('fit','validation','test'):
        rows=json.loads((ROOT/split/'release/cases.json').read_text())
        counts={k:sum(classify(r)==k for r in rows)for k in ('unreached','exact','raw_render_only','other_mismatch')}
        sums[split]=dict(denominators=counts,raw_render=details(split,rows),complete_arms=[int(v)for v in np.sum([r['goals']for r in rows],axis=0)])
        if split!='test':continue
        use=[r for r in rows if classify(r)in ('exact','raw_render_only')]
        with np.load(ROOT/'fits/test_predictions.npz')as z:
            ix={v:i for i,v in enumerate(z['ids'])};ids=[ix[r['id']]for r in use];sc={m:z[m][ids]for m in METHODS}
        d={k:np.asarray([r[k]for r in use])for k in ('id','suite','task','scene','fork')}
        sums[split]['actuation_equivalent']=performance(d,np.asarray([r['goals']for r in use]),np.asarray([r['calls']for r in use]),np.asarray([r['steps']for r in use]),sc)
    sums['definition']='Exact cohort remains primary. Sensitivity adds raw-camera hash discrepancies only when the enrolled fork time, complete native physics, robot state, applied-action and active-plan prefix, observation window and model features at the actual fork all match. The retained raw camera differences can precede the captured 12-frame observation window.'
    record(ROOT/'render_sensitivity.json',sums);record(ROOT/'reader/render_sensitivity.json',sums)
    return sums
if __name__=='__main__':run()
