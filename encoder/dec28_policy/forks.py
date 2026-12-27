"""Audit action-prefix equality before a timed refresh can causally separate two policies."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np


def run(root):
    root=Path(root);groups=defaultdict(dict)
    for gp in ('test','disturbance','transfer','breakdown'):
        for p in sorted((root/'native'/gp).glob('*/*.npz')):
            rep,seed,kind,*noise=p.parent.name.split('_')
            groups[(gp,rep,seed,tuple(noise),p.stem)][kind]=p
    records=[]
    for (gp,rep,seed,noise,scene),arms in groups.items():
        for a,b in [('signed','fixed'),('direct','fixed'),('signed','direct'),('live','fixed')]:
            if a not in arms or b not in arms:continue
            with np.load(arms[a]) as x, np.load(arms[b]) as y:
                n=min(len(x['applied']),len(y['applied']))
                cx=x['calls'];cy=y['calls']
                difference=sorted(i for i in set(cx.tolist())^set(cy.tolist()) if i<n)
                fork=difference[0] if difference else n
                du=np.max(abs(x['applied'][:fork]-y['applied'][:fork]),axis=1) if fork else np.zeros(0)
                dq=np.max(abs(x['q'][:fork]-y['q'][:fork]),axis=1) if fork else np.zeros(0)
                divergent=np.flatnonzero(du!=0);divq=np.flatnonzero(dq!=0)
                records.append(dict(group=gp,rep=rep,fit_seed=seed,noise=list(noise),scene=scene,pair=[a,b],
                    common_weight=str(x['actor'])==str(y['actor']),same_initial_camera=str(x['camera'])==str(y['camera']),
                    same_initial_physics=str(x['reset'])==str(y['reset']),first_clock_fork=int(fork) if difference else None,
                    first_early_command=int(divergent[0]) if len(divergent) else None,early_command_max=float(du.max(initial=0)),
                    first_early_state=int(divq[0]) if len(divq) else None,early_state_max=float(dq.max(initial=0)),
                    exact_prefix=not len(divergent) and not len(divq)))
    path=root/'audit/forks.json';tmp=path.with_suffix('.part');tmp.write_text(json.dumps(records,separators=(',',':')));tmp.replace(path)
    return dict(pairs=len(records),exact_before_refresh=sum(r['exact_prefix'] for r in records),
                same_initial_physics=sum(r['same_initial_physics'] for r in records),same_initial_camera=sum(r['same_initial_camera'] for r in records))
