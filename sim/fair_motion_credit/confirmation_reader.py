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
    dest=root/'reader/reserved'
    dest.mkdir(exist_ok=True)
    cases=json.loads((raw/'roster.json').read_text())
    episodes=[]
    for job in cases:
        if job['tag']!='fixed10':
            continue
        case=job['case'];arms={};tapes=[];label=case['id']
        for tag in ARMS:
            path=raw/tag/(case['id']+'.npz')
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
    assert len(episodes)==16
    data=dict(arms=list(ARMS),episodes=episodes,thresholds=locked['thresholds'])
    (dest/'data.js').write_text('const study='+json.dumps(data,separators=(',',':'),allow_nan=False)+';')
    (dest/'index.html').write_text(Path(__file__).with_name('confirmation_reader.html').read_text())
    return len(episodes)
