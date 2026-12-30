"""Locate a policy pair's first different clock decision in its actual common physical history."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from audit import write


def phase(tape,tick):
    target=tape['terminals'].astype(int)
    if not len(target):
        return 'no_named_free_target'
    history=slice(None,tick+1)
    grasp=tape['grasp'][history][:,target]
    if (grasp & (tape['rise'][history][:,target]>.025)).any():
        return 'after_held_lift'
    if grasp.any():
        return 'after_bilateral_grasp'
    if tape['finger'][history][:,target].any():
        return 'after_first_finger_touch'
    return 'before_any_target_contact'


def evidence(group,a,b,case):
    first=case['first_changed_clock']
    left=group/'trials'/a/(case['id']+'.npz')
    right=group/'trials'/b/(case['id']+'.npz')
    with np.load(left) as x,np.load(right) as y:
        if first is None:
            origin='identical_clock_through_common_termination'
            injection='identical_clock'
            common_physical=True
        else:
            origin=phase(x,first)
            common_physical=origin==phase(y,first)
            injection=('before_displaced_camera' if first<=22 else 'after_displaced_camera') if float(x['dy']) else 'nominal'
        return dict(id=case['id'],origin=origin,displacement_relation=injection,
                    shared_stage=common_physical,strict=case['strict'],first_changed_tick=first,
                    outcome=case['goals'])


def totals(rows):
    def outcomes(group):
        return dict(n=len(group), live_only=sum(a['outcome']==[True,False] for a in group),
                    other_only=sum(a['outcome']==[False,True] for a in group),
                    both=sum(all(a['outcome']) for a in group), neither=sum(not any(a['outcome']) for a in group))
    groups=defaultdict(list)
    for row in rows:
        groups[row['origin']].append(row)
    pulses=defaultdict(list)
    for row in rows:
        pulses[row['displacement_relation']].append(row)
    return dict(n=len(rows),all_start_to_first_decision_strict=sum(r['strict'] for r in rows),
                physical_prefix_stages_equal=sum(r['shared_stage'] for r in rows),
                by_first_changed_phase={k:outcomes(v) for k,v in groups.items()},
                by_physical_displacement={k:outcomes(v) for k,v in pulses.items()},cases=rows)


def report(root):
    result={}
    for folder in sorted(root.rglob('paired_audit')):
        group=folder.parent
        if not (group/'trials').is_dir():
            continue
        for comp in sorted(folder.iterdir()):
            arms=comp.name.split('__')
            if len(arms)!=2 or not arms[0].endswith('_live'):
                continue
            rows=[]
            for path in sorted(comp.glob('*.json')):
                cache=group/'boundary_phase'/comp.name/path.name
                if cache.exists():
                    row=json.loads(cache.read_text())
                else:
                    row=evidence(group,*arms,json.loads(path.read_text()))
                    write(cache,row)
                rows.append(row)
            if rows:
                result[str((group/comp.name).relative_to(root))]=totals(rows)
    write(root/'boundary_phase.json',dict(
        definition='For each same-weight intervention, the first distinct decision occurs before applying its command. Take the most advanced named-target event recorded by this point in the real, common history: literal finger contact, bilateral pads grasp, or held lift exceeding 25 mm above reset height. The first camera after displacement is tick 23. Goal differences within these categories are descriptive; later decisions and the physical path can also differ.',
        cohorts=result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    report(p.parse_args().root)
