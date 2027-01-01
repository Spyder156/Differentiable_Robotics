"""Check mirrored trajectories while they arrive, without opening task outcomes."""
import collections
import hashlib
import json
from pathlib import Path
import time

import numpy as np

folder=Path('/media/raghav/HardDrive1/ActionTokenisation/attention_confirmation')
records={}
state={}
start=time.monotonic()
while True:
    for f in sorted((folder/'native').glob('*.npz')):
        if f.name in records:continue
        with np.load(f) as z:
            cmd=z['actions'];plan=z['plans'];ticks=z['ticks'];signed=z['initial'].tolist()
            if not np.array_equal(np.arange(0,len(cmd),8),ticks) or not np.array_equal(np.concatenate(plan[:,:8])[:len(cmd)],cmd):raise ValueError(f)
            if not all(len(s)==64 for s in signed):raise ValueError(f)
            key=tuple(f.stem.split('_')[:3])
            if key in state and state[key]!=signed:raise ValueError(('Starting physical state changed',f))
            state[key]=signed
        records[f.name]=[len(cmd),len(ticks)]
    if records:
        layouts=collections.Counter(f.split('_')[2] for f in records)
        report=dict(physically_archived=len(records),distinct_starts=len(state),per_layout=layouts,
                    verified_commands=sum(x[0] for x in records.values()),verified_planner_calls=sum(x[1] for x in records.values()),
                    checked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        p=folder/'trace_progress.json';tmp=p.with_suffix('.part')
        tmp.write_text(json.dumps(report,indent=2));tmp.replace(p)
    if (folder/'complete.json').exists() and len(records)+len(list((folder/'native').glob('*.alias')))==1320:
        break
    time.sleep(20)
