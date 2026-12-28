from pathlib import Path
import json,sys
import numpy as np
from protocol import save
from report import taskstat

def run(root):
    base=json.loads((root/'scores.json').read_text())['audit'];spec={r['key']:r for r in json.loads((root/'protocol.json').read_text())['cases'] if r['split']=='test'}
    pool=[];references=[]
    for key,r in spec.items():
        with np.load(root/'diagnostic'/(key+'.npz'))as f:s=json.loads(str(f['record']))
        for mode,v in s['reference'].items():references.append(dict(case=key,suite=r['suite'],task=r['task'],family=r['family'],matched=base['per_case'][key]['matched'],modality=mode,**v))
        for row in s['paths']:
            x,y=row['physical_rmse'];side=0 if x<y else 1
            for modality,v in row['results'].items():
                measures={}
                for m in v[0]:
                    a,b=v[0][m],v[1][m]
                    tied=abs(a-b)<=1e-6*max(1.,abs(a),abs(b));measures[m]=.5 if tied else float((a>b)==(side==0))
                pool.append(dict(case=key,suite=r['suite'],task=r['task'],family=r['family'],matched=base['per_case'][key]['matched'],physical_margin_mm=abs(x-y),winner=side,modality=modality,source_order=row['order'],source_method=row['method'],measures=measures))
    stats={};pairs={}
    for tag,fn in [('all_distinct',lambda r:True),('loop',lambda r:r['family']=='loop'),('excursions',lambda r:r['family']=='excursions')]:
        stats[tag]={};pairs[tag]={}
        for k in ('raw1260','actor64'):
            rr=[r for r in pool if fn(r) and r['modality']==k and r['matched'] and r['physical_margin_mm']>2]
            stats[tag][k]={m:taskstat(rr,[r['measures'][m]for r in rr])for m in rr[0]['measures']} if rr else {}
            pairs[tag][k]={a+'_minus_'+b:taskstat(rr,[r['measures'][a]-r['measures'][b]for r in rr])for a,b in [('signed_area','unsigned_area'),('prefix_area','set'),('prefix_area','aligned'),('signed_area','aligned')]} if rr else {}
    save(root/'diagnostic_scores.json',dict(frozen_design=json.loads((root/'geometry_protocol.json').read_text()),real_source_paths=references,distinct_measurements=len(pool)//2,included_per_modality=sum(r['matched']and r['physical_margin_mm']>2 and r['modality']=='actor64'for r in pool),
        task_balanced_accuracy=stats,paired=pairs,interpretation='Predict the physically closer reference order from the actually recorded camera path. Endpoint is canonically shared and ties receive half credit. Negative control unsigned_area is absolute signed-area cosine, preserving its magnitude while discarding orientation. Each distinct physical action sequence enters once per start. These are offline recognition scores; controllers cannot access the future observed path.'))
    save(root/'diagnostic_rows.json',pool)
if __name__=='__main__':run(Path(sys.argv[1]))
