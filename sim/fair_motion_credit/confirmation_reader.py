"""Render all reserved policy treatments on their recorded, paired physical starting states."""
import json
from pathlib import Path

import numpy as np

from confirm import ARMS
from protocol import digest
from reader import sheet


def build(root):
    raw=root/'onpolicy/confirmation'
    if not (raw/'summary.json').exists():
        return 0
    locked=json.loads((raw/'ready.json').read_text())
    score=json.loads((raw/'summary.json').read_text())
    assert score['lock']==digest(raw/'ready.json') and score['complete']==112
    cases=json.loads((raw/'roster.json').read_text())
    return build_films(raw,root/'reader/reserved',cases,ARMS,16,locked['thresholds'])


def build_mature(root):
    from mature_protocol import TAGS
    base=root/'mature'
    if not (base/'summary.json').exists():
        return 0
    result=json.loads((base/'summary.json').read_text())
    if not result['matched_starts']:
        return 0
    cases=[c for c in json.loads((base/'target_roster.json').read_text()) if c['wave']<=result['balanced_wave']]
    lock=json.loads((base/'native/deployment_lock.json').read_text())
    cuts={k:dict(selected_updates=v['updates']) for k,v in lock['thresholds'].items()}
    labels=dict(fixed10='Fixed every ten',warm_direct='Original learned direct clock',warm_turn='Original learned geometric clock',
                true_direct='Direct · 60 real-return updates',masked_direct='Direct · 60 masked updates',
                true_turn='Geometric · 60 real-return updates',masked_turn='Geometric · 60 masked updates')
    desc='All seven policies execute the same mature action motor. Two clocks retain their original imitation-trained weights and thresholds. The four return-trained or masked comparisons completed exactly 60 updates each and were separately calibrated to the same source query cost. Every film shows the real robot from a fresh held-out start.'
    return build_films(base/'native',root/'reader/mature',cases,TAGS,result['matched_starts'],cuts,
                       dict(names=labels,initial=['masked_turn','true_turn'],headline='Does native reward help the mature action policy?',description=desc))


def build_films(raw,dest,cases,tags,expected,thresholds,extra=None,by_tag=None):
    dest.mkdir(exist_ok=True)
    episodes=[]
    for job in cases:
        if job['tag']!='fixed10':
            continue
        case=job['case'];arms={};tapes=[];label=case['id']
        for tag in tags:
            path=(by_tag or {}).get(tag,raw)/tag/(case['id']+'.npz')
            with np.load(path) as tape:
                label=str(tape['task_name'])
                tapes.append((tape['front'],tape['wrist']))
                targets=tape['terminals'].astype(int)
                held=tape['grasp'][:,targets] & (tape['rise'][:,targets]>.025)
                arms[tag]=dict(ticks=tape['frames'].tolist(),launch=tape['launch'].tolist(),steps=int(tape['steps']),
                               goal=int(tape['success']),used=len(tape['launch']),has_target=bool(len(targets)),
                               held_ticks=np.flatnonzero(held.any(1)).tolist(),grip=tape['a'][:,-1].astype(int).tolist())
        filename=case['id']+'.jpg';size=sheet(dest/filename,tapes)
        episodes.append(dict(id=case['id'],instruction=label,exposure=case['exposure'],arms=arms,size=size,image=filename))
    assert len(episodes)==expected
    data=dict(arms=list(tags),episodes=episodes,thresholds=thresholds,**(extra or {}))
    (dest/'data.js').write_text('const study='+json.dumps(data,separators=(',',':'),allow_nan=False)+';')
    (dest/'index.html').write_text(Path(__file__).with_name('confirmation_reader.html').read_text())
    return len(episodes)
