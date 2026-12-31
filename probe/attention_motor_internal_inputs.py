"""Record public source identity, sampling and trajectory lengths without scoring target outcomes."""
import hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np
root=Path('/workspace/attention_internal')
rows=json.loads((root/'roster.json').read_text());count=Counter();frames=Counter();files={}
for row in rows:
    eid,task,split=row['id'],row['task'],row['split']
    path=root/'data'/f'ep{eid}.npz'
    with np.load(path) as z:
        q,a=z['q'],z['a'];assert q.shape==(len(a),8) and a.shape[1]==7 and int(z['task'])==task
        assert np.isfinite(q).all() and np.isfinite(a).all()
        assert z['rgb'].shape==(len(a),2,64,64,3)
    with path.open('rb') as f:files[str(eid)]=hashlib.file_digest(f,'sha256').hexdigest()
    count[split]+=1;frames[split]+=len(q)
out=dict(roster_sha=hashlib.sha256((root/'roster.json').read_bytes()).hexdigest(),episodes=count,frames=frames,files=files,
         provenance='Pinned public release; complete RGB/state/action traces. Native reset prev is zero; t>0 uses the actual a[t-1] command. Outer temporal taps -8,-6,-4,-2,0 never cross source episode bounds. Native version accumulates actual issued commands for the same taps.')
(root/'input_receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(count,frames)
