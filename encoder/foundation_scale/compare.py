"""Compare scaled and small clocks on exactly paired physical starts and fixed-eight controls."""
import argparse
import json
from pathlib import Path
import numpy as np


def run(root):
    all_groups={}
    for cohort in ('long','new'):
        small,large=[root/(v+'_'+cohort) for v in ('small','large')]
        if not all((p/'outcomes.json').is_file() for p in (small,large)):continue
        worlds=[json.loads((p/'outcomes.json').read_text()) for p in (small,large)]
        starts=sorted(set(worlds[0]['complete_starts']) & set(worlds[1]['complete_starts']))
        if not starts:continue
        cases=[r for r in json.loads((small/'protocol.json').read_text())['native_panel'] if r['init'] in starts]
        rows=[]
        for c in cases:
            stem=f't{c["task"]:02d}_i{c["init"]:02d}_'
            values={};verified=[]
            for size,p in [('small',small),('large',large)]:
                for m in ('fixed8','free','geometry'):
                    with np.load(p/'native'/(stem+m+'.npz')) as z:
                        verified.append((str(z['sim_digest']),str(z['camera_digest'])))
                        values[size+'_'+m]=[int(z['success']),int(z['steps']),len(z['cuts'])]
            with np.load(small/'native'/(stem+'fixed8.npz')) as a,np.load(large/'native'/(stem+'fixed8.npz')) as b:
                if any(not np.array_equal(a[k],b[k]) for k in ('cuts','action','plans','rgb','wrist','q','success')):raise ValueError('Fixed-eight actions or observations differ across scales')
            if len(set(verified))!=1:raise ValueError('Different scene in size comparison')
            rows.append(dict(**c,arms=values))
        totals={m:np.array([r['arms'][m] for r in rows]).sum(0).tolist() for m in rows[0]['arms']}
        def ci(values):
            by_task=[np.mean([v for v,r in zip(values,rows) if r['task']==t]) for t in sorted({r['task'] for r in rows})]
            draws=np.random.default_rng(251225).choice(by_task,(12000,len(by_task))).mean(1)
            return dict(mean=float(np.mean(by_task)),task_95=np.quantile(draws,[.025,.975]).tolist())
        def wins(row,m):return row['arms'][m][0]
        geometric=np.array([wins(r,'large_geometry')-wins(r,'small_geometry') for r in rows])
        scalar=np.array([wins(r,'large_free')-wins(r,'small_free') for r in rows])
        all_groups[cohort]=dict(starts=starts,paired_starts=len(rows),totals=totals,geometry_large_minus_small=ci(geometric),
            free_large_minus_small=ci(scalar),interaction=ci(geometric-scalar),rows=rows,fixed8_exact=True)
    if all_groups:
        p=root/'native_scaling.json';tmp=p.with_suffix('.part');tmp.write_text(json.dumps(all_groups,indent=2));tmp.replace(p)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
