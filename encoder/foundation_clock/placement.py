"""Separate a policy's preferred durations from their placement on individual held-out histories."""
import argparse
import json
from pathlib import Path
import numpy as np


def score(source,heads,out):
    spec=json.loads((source/'protocol.json').read_text())
    rows=[r for r in spec['windows'] if r['split']=='test']
    val=[r for r in spec['windows'] if r['split']=='calibration']
    costs=lambda rs:np.stack([np.load(source/'costs'/(r['name']+'.npz'))['cost'] for r in rs])
    c=costs(rows);cal=costs(val);best=int(cal.mean(0).argmin())
    data=json.loads(heads.read_text());tasks=np.array([r['task'] for r in rows]);episodes=np.array([r['episode'] for r in rows])
    if 'results' in data:
        groups={f'{track}_{count}':data['results'][track][str(count)] for track in ('matched','exposure') for count in (240,960,1920)}
        if data['keys']!=[r['name'] for r in rows]:raise ValueError('Scaled cost rows differ')
    else:groups={'original':data}
    result={}
    for group,heads in groups.items():
        result[group]={}
        for mode in ('geometry','free'):
            rec=heads[mode]
            if 'keys' in rec and rec['keys']!=[r['name'] for r in rows]:raise ValueError('Cost rows differ')
            selected=np.array(rec['choices'] if 'choices' in rec else rec['chosen'],int)
            native=c[np.arange(len(rows)),selected];donated=[]
            for i in range(len(rows)):
                eligible=(tasks==tasks[i]) & (episodes!=episodes[i])
                if not eligible.any():raise ValueError('No independent test episode for this instruction')
                donated.append(c[i,selected[eligible]].mean())
            donated=np.asarray(donated);effects=[(native-donated)[tasks==t].mean() for t in sorted(set(tasks))]
            samples=np.random.default_rng(251225).choice(effects,(10000,len(effects))).mean(1)
            result[group][mode]=dict(own=float(native.mean()),donated_same_instruction=float(donated.mean()),own_minus_donated_task_mean=float(np.mean(effects)),
                task_95=np.quantile(samples,[.025,.975]).tolist(),durations=np.bincount(selected,minlength=5).tolist())
    doc=dict(n=len(rows),fixed_duration_costs=c.mean(0).tolist(),validation_fixed_duration=best+6,validation_selected_cost=float(c[:,best].mean()),
             uniform_expected=float(c.mean()),hindsight=float(c.min(1).mean()),models=result,
             interpretation='Donors share the instruction but come from other expert demonstration episodes. This is an offline exact expectation over observed cost tables.')
    temp=out.with_suffix('.part');temp.write_text(json.dumps(doc,indent=2));temp.replace(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('heads',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();score(a.source,a.heads,a.out)
