"""Describe the first clock disagreement before closed-loop states can diverge."""
from pathlib import Path
import json
import numpy as np


def measure(root, audit):
    cases=[]
    for pair in audit['paired_starts']:
        if {pair['mode'],pair['other']}!={'geometry','fixed8'}:continue
        key=pair['case'];t=pair['fork']
        row={'case':key,'first_different_query_tick':None,'exact_shared_prefix':all(pair['same'].values())}
        with np.load(root/'native'/(key+'_geometry.npz')) as geo,np.load(root/'native'/(key+'_fixed8.npz')) as fixed:
            if t<min(len(geo['action']),len(fixed['action'])):
                geo_queries=bool(t in geo['cuts']);fixed_queries=bool(t in fixed['cuts'])
                if geo_queries==fixed_queries:raise ValueError('Missing the declared first divergent query')
                if row['exact_shared_prefix'] and not np.array_equal(geo['q'][t],fixed['q'][t]):raise ValueError('Different pre-action states')
                a,b=geo['action'][t].astype(float),fixed['action'][t].astype(float)
                row.update(first_different_query_tick=t,requesting_clock='geometry' if geo_queries else 'fixed8',
                           geometry_command=a.tolist(),fixed_command=b.tolist(),
                           translation_command_l2=float(np.linalg.norm(a[:3]-b[:3])),
                           gripper_absolute_difference=float(abs(a[6]-b[6])),opposite_gripper_sign=bool((a[6]>0)!=(b[6]>0)))
        cases.append(row)
    if len(cases)!=audit['n']:raise ValueError('Native first-decision analysis missing task')
    eligible=[r for r in cases if r['exact_shared_prefix'] and r['first_different_query_tick'] is not None]
    summary=dict(tasks=len(cases),exact_divergent_pairs=len(eligible),per_task=cases)
    if eligible:
        vals=[r['translation_command_l2'] for r in eligible]
        summary.update(median_first_divergence_tick=float(np.median([r['first_different_query_tick'] for r in eligible])),
                       median_translation_command_l2=float(np.median(vals)),translation_command_l2_range=[min(vals),max(vals)],
                       opposite_gripper_signs=sum(r['opposite_gripper_sign'] for r in eligible))
    return summary
