"""Report causal decisions at native event times, preserving each trial's elapsed clock."""
from pathlib import Path
import json,sys
import numpy as np
p=Path(sys.argv[1]);result={}
for path in sorted(p.glob('*_chronology.npz')):
    with np.load(path) as f:
        h=f['height'][::2];m=f['meta'][::2];s=f['score'];pr=f['forecast'];events={}
        for lo,hi in [(0,45),(65,h.shape[1])]:
            for i,physical in enumerate(h):
                above=(physical[lo:hi]>.04).any(1)
                if not above.any():continue
                j=int(np.flatnonzero(above)[0])+lo;g=int(physical[j].argmax());a=2*i+g;b=2*i+1-g
                for label,offset in [('eight_controls_before',-4),('first_above_4cm',0),('eight_controls_after',4)]:
                    k=j+offset
                    if k<4 or k>=hi or k>=len(physical) or (offset<0 and np.any(physical[k]>.04)):continue
                    events.setdefault(label,[]).append((int(m[i,0]), float(.5+.5*np.sign(s[a,k-4]-s[b,k-4])),float(.5+.5*np.sign(pr[a,k-4]-pr[b,k-4])),.5*(float(s[a,k-4]>0)+float(s[b,k-4]<0))))
        name=path.name.removesuffix('_chronology.npz');result[name]={}
        for label,evs in events.items():
            arr=np.array(evs);groups=[arr[arr[:,0]==g,1].mean() for g in np.unique(arr[:,0])]
            ci=np.quantile(np.random.default_rng(173).choice(groups,(4000,len(groups))).mean(1),[.025,.975]).tolist()
            result[name][label]=dict(n=len(arr),layout_ci=ci,matched_turn=float(arr[:,1].mean()),matched_forecast=float(arr[:,2].mean()),single_goal_sign=float(arr[:,3].mean()))
(p/'native_event_metrics.json').write_text(json.dumps(result,indent=2))
