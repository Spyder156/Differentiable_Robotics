"""Compare scaled and small clocks on exactly paired physical starts and fixed-eight controls."""
import argparse
import json
from pathlib import Path
import numpy as np


def run(root):
    all_groups={}
    audited={}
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
                different={}
                for field in ('cuts','action','plans','rgb','wrist','q','success'):
                    x,y=a[field],b[field]
                    if np.array_equal(x,y):continue
                    if x.ndim and y.ndim and x.shape[1:]==y.shape[1:]:
                        common=min(len(x),len(y))
                        delta=abs(x[:common].astype(float)-y[:common].astype(float))
                        changed=np.flatnonzero((delta!=0).reshape(common,-1).any(1))
                        different[field]=dict(first_index=int(changed[0]) if len(changed) else common,
                            max_abs_on_common_length=float(delta.max()) if common else None,
                            length=[len(x),len(y)])
                    else:different[field]=dict(small=x.tolist(),large=y.tolist())
            if len(set(verified))!=1:raise ValueError('Different scene in size comparison')
            rows.append(dict(**c,arms=values,common_fixed8_exact=not different,fixed8_differences=different))
        totals={m:np.array([r['arms'][m] for r in rows]).sum(0).tolist() for m in rows[0]['arms']}
        def ci(values):
            by_task=[np.mean([v for v,r in zip(values,rows) if r['task']==t]) for t in sorted({r['task'] for r in rows})]
            draws=np.random.default_rng(251225).choice(by_task,(12000,len(by_task))).mean(1)
            return dict(mean=float(np.mean(by_task)),task_95=np.quantile(draws,[.025,.975]).tolist())
        def wins(row,m):return row['arms'][m][0]
        geometric=np.array([wins(r,'large_geometry')-wins(r,'small_geometry') for r in rows])
        scalar=np.array([wins(r,'large_free')-wins(r,'small_free') for r in rows])
        good=np.array([r['common_fixed8_exact'] for r in rows])
        interaction=geometric-scalar
        def sensitivity(v,bound):
            unknown=int((~good).sum())
            known=v[good].sum()
            return [float((known-unknown*bound)/len(v)),float((known+unknown*bound)/len(v))]
        result=dict(starts=starts,paired_starts=len(rows),totals=totals,geometry_large_minus_small=ci(geometric),
            free_large_minus_small=ci(scalar),interaction=ci(interaction),rows=rows,fixed8_exact=bool(good.all()),
            exact_controls=int(good.sum()),same_fixed_success=sum(r['arms']['small_fixed8'][0]==r['arms']['large_fixed8'][0] for r in rows),
            sensitivity=dict(geometry=sensitivity(geometric,1),free=sensitivity(scalar,1),interaction=sensitivity(interaction,2)))
        audited[cohort]=result
        if good.all():all_groups[cohort]=result
    if audited:
        for filename,groups in [('native_scaling_audit.json',audited),('native_scaling.json',all_groups)]:
            p=root/filename;tmp=p.with_suffix('.part');tmp.write_text(json.dumps(groups,indent=2));tmp.replace(p)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
