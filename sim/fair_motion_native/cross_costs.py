"""Compare physically rate-calibrated clocks against every designated common-motor baseline."""
import argparse
import json
from pathlib import Path

from audit import audit,index,write
from statistics import compare


def run(root,full=False):
    path=root/'native_rate/threshold_lock.json';new=root/'native_rate/final/9600';primary=root/'final/9600'
    if not path.exists() or not (new/'trials').exists():return
    raw=index(root);primary_rows=audit(primary,root,raw,full);calibrated=audit(new,root,raw,full);obs=[]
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
    scores={};dest=root/'native_rate/comparison'
    for a,b in pairs:
        result={}
        for label,mask in [('all',lambda r:True),('familiar',lambda r:r['exposure']=='familiar'),('long',lambda r:r['exposure']=='withheld_long')]:
            item=compare(dest,obs,a,b,mask,label=='all')
            if item:result[label]=item
        if result:scores['.'.join(a)+'__'+'.'.join(b)]=result
    write(dest/'cost_contrasts.json',dict(study='Causal physical cost calibration',
        source_selection=json.loads(path.read_text()),independent_source_check=json.loads((root/'native_rate/source_check.json').read_text()) if (root/'native_rate/source_check.json').is_file() else None,
        paired=scores,n_source_inputs=6,n_target_per_arm=80))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--full',action='store_true');a=p.parse_args();run(a.root,a.full)
