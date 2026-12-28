"""Matched first-onset forecast while both real mugs are still below height criterion."""
from pathlib import Path
import sys,json
import numpy as np
root=Path(sys.argv[1]);results={}
for path in sorted(root.glob('*_chronology.npz')):
    with np.load(path) as f:
        h=f['height'][::2];m=f['meta'][::2];p=f['forecast'];s=f['score']
        rows=[]
        for i,trial in enumerate(h):
            for start,end in [(0,45),(65,len(trial))]:
                a=np.flatnonzero((trial[start:end]>.04).any(1))
                if not len(a):continue
                j=start+a[0];k=j-4
                if k<4 or (trial[k]>.04).any():continue
                g=int(trial[j].argmax());ep=2*i+g;other=2*i+1-g
                rows.append(dict(group=int(m[i,0]),rep=int(m[i,1]),attempt=int(start!=0)+1,matched_probability=float(np.sign(p[ep,k-4]-p[other,k-4])*.5+.5),matched_turn=float(np.sign(s[ep,k-4]-s[other,k-4])*.5+.5)))
        key=path.name.removesuffix('_chronology.npz')
        results[key]=dict(n=len(rows),already_elevated=0,forecast_ranking=float(np.mean([r['matched_probability']for r in rows])),turn_ranking=float(np.mean([r['matched_turn']for r in rows])),rows=rows)
(root/'pre_onset.json').write_text(json.dumps(results,indent=2))
