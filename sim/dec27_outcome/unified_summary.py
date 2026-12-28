"""Validate equal paired controls and describe dense execution without a planner-count fiction."""
import json,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]);spec=json.loads((root/'lock.json').read_text());scores={m:dict(success=0,controls=0,real_destination_queries=0)for m in spec['modes']};rows=[]
for s,t,i in spec['cases']:
    init=set();arms={}
    for m in spec['modes']:
        with np.load(root/f'{s}_t{t:02}_i{i:02}_{m}.npz') as f:
            n=int(f['steps']);cuts=f['cuts'];dense=str(f['clock'])=='dense'
            assert n==len(f['action'])==len(f['q'])==int(f['motor_outputs']) and np.isfinite(f['action']).all()
            assert len(cuts)==0 if dense else np.array_equal(cuts,np.arange(0,n,10))
            init.add((str(f['fingerprint']),str(f['initial'])));arms[m]=dict(success=bool(f['success']),steps=n,cuts=len(cuts))
            scores[m]['success']+=int(f['success']);scores[m]['controls']+=n
            scores[m]['real_destination_queries']=None if dense else scores[m]['real_destination_queries']+len(cuts)
    assert len(init)==1;rows.append(dict(suite=s,task=t,initial=i,arms=arms))
(root/'summary.json').write_text(json.dumps(dict(n=len(rows),scores=scores,rows=rows),indent=2))
