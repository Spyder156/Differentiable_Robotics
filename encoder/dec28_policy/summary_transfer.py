"""Aggregate paired independent instruction transfers without changing primary evaluation."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from audit import read_trial,summarize,interval


def integrate(root,summary,individuals):
    p=root/'transfer/protocol.json'
    if not p.exists():
        return
    spec=json.loads(p.read_text()); goals={(r['task'],spec['init'],s) for r in spec['instructions'] for s in spec['seeds']}
    family={r['task']:r['scene'].split('_SCENE')[0] for r in spec['instructions']};modes=defaultdict(dict)
    for path in sorted((root/'native/transfer').glob('*/*.npz')):
        rep,seed,clock=path.parent.name.split('_')
        row=read_trial(path);key=(row['task'],row['init'],row['seed'])
        if key not in goals:raise ValueError(f'Unknown transfer case {key}')
        tag=rep+'_'+clock;modes[tag][key]=row
        individuals.append(dict(collection='transfer',tag=tag,**{k:v for k,v in row.items() if k not in ('phase','file')}))
    summary['counts']['transfer']=sum(len(v) for v in modes.values())
    summary['planned']['transfer']=len(goals)*len(spec['reps'])*len(spec['clocks'])
    for tag,rows in modes.items():
        summary['outcomes']['transfer/'+tag]={'novel90':summarize(list(rows.values()))}
    comparisons=[(rep+'_'+a,rep+'_'+b) for rep in spec['reps'] for a,b in [('signed','fixed'),('direct','fixed'),('signed','direct')]]
    comparisons.extend((a+'_'+clock,b+'_'+clock) for clock in spec['clocks'] for a,b in [('straight','predictive'),('predictive','dino'),('straight','dino')])
    for a,b in comparisons:
        keys=sorted(modes[a].keys()&modes[b].keys())
        r=dict(complete=len(keys)==len(goals),pairs=len(keys),planned=len(goals))
        if r['complete']:
            mismatches=[k for k in keys if modes[a][k]['start']!=modes[b][k]['start']]
            if mismatches:
                r.update(complete=False,paths_complete=True,initial_mismatches=mismatches)
                summary['contrasts'].append(dict(collection='transfer',first=a,second=b,results={'novel90':r}))
                continue
            d=[modes[a][k]['success']-modes[b][k]['success'] for k in keys]
            r.update(first=sum(modes[a][k]['success'] for k in keys),second=sum(modes[b][k]['success'] for k in keys),
                     difference=float(np.mean(d)),gains=d.count(1),losses=d.count(-1),task_bootstrap_95=interval(d,[(family[k[0]],k[0]) for k in keys]))
        summary['contrasts'].append(dict(collection='transfer',first=a,second=b,results={'novel90':r}))
