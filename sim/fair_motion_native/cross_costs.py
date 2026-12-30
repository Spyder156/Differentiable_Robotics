"""Compare physically rate-calibrated clocks against every designated common-motor baseline."""
import argparse
import json
from pathlib import Path

from audit import audit,index,write
from statistics import compare


def panel(root,raw,kind,full):
    path=root/'native_rate/threshold_lock.json';new=root/'native_rate'/kind/'9600';primary=root/kind/'9600'
    if not path.exists() or not (new/'trials').exists():return
    primary_rows=audit(primary,root,raw,full);calibrated=audit(new,root,raw,full);obs=[]
    for namespace,group,rows in [('original',primary,primary_rows),('calibrated',new,calibrated)]:
        for original in rows.values():
            tag=original['tag']
            if '_11_' not in tag:continue
            if not (tag.startswith(('turn_','direct_','fixed_','conventional_'))):continue
            row=dict(original);row['path']=str((group/row['path']).absolute());row['tag']=namespace+'_'+tag;obs.append(row)
    pairs=[(('calibrated_turn','live'),('calibrated_turn','donor')),(('calibrated_turn','live'),('calibrated_direct','live'))]
    for m in ('turn','direct'):
        for comparator in ((f'original_{m}','live'),(f'original_{m}','at10'),('original_fixed','live'),('original_conventional','live')):
            pairs.append(((f'calibrated_{m}','live'),comparator))
    scores={}
    if kind=='stress':
        pairs.extend([(('calibrated_turn','live'),('calibrated_turn','opposite')),
                      (('calibrated_turn','opposite'),('calibrated_turn','donor'))])
        dest=root/'native_rate/shift_comparison'
        strata=[('negative_y',lambda r:r['dy']<0),('positive_y',lambda r:r['dy']>0)]
        title='Exploratory physical displacement with thresholds previously frozen on separate nominal source episodes'
    else:
        dest=root/'native_rate/comparison'
        strata=[('familiar',lambda r:r['exposure']=='familiar'),('long',lambda r:r['exposure']=='withheld_long')]
        title='Causal physical cost calibration'
    for a,b in pairs:
        result={}
        for label,mask in [('all',lambda r:True),*strata]:
            item=compare(dest,obs,a,b,mask,label=='all')
            if item:result[label]=item
        if result:scores['.'.join(a)+'__'+'.'.join(b)]=result
    write(dest/'cost_contrasts.json',dict(study=title,
        source_selection=json.loads(path.read_text()),independent_source_check=json.loads((root/'native_rate/source_check.json').read_text()) if (root/'native_rate/source_check.json').is_file() else None,
        paired=scores,n_source_inputs=6,n_target_per_arm=24 if kind=='stress' else 80))


def run(root,full=False):
    raw=index(root)
    for kind in ('final','stress'):
        panel(root,raw,kind,full)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--full',action='store_true');a=p.parse_args();run(a.root,a.full)
