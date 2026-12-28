"""Honor native goal predicates and count only fully paired task/start cells."""
import json
from pathlib import Path
import sys
import numpy as np
root=Path(sys.argv[1]);lock=json.loads((root/'lock.json').read_text());rows=[]
for s,t,n in lock['cases']:
    modes={};fp=set();im=set()
    for m in lock['modes']:
        path=root/f'{s}_t{t:02}_i{n:02}_{m}.npz'
        if not path.exists():break
        with np.load(path) as f:
            action=f['action'];steps=int(f['steps']);assert np.all(np.isfinite(action)) and action.shape==(steps,7)
            assert np.array_equal(f['cuts'],np.arange(0,steps,10))
            modes[m]=dict(success=bool(f['success']),steps=steps,calls=len(f['cuts']),abs_command=float(abs(action).mean()),mean_step_change=float(abs(np.diff(action,axis=0)).mean()))
            fp.add(str(f['fingerprint']));im.add(str(f['initial']))
    if len(modes)!=len(lock['modes']):continue
    assert len(fp)==len(im)==1
    rows.append(dict(suite=s,task=t,init=n,arms=modes))
res=dict(planned=len(lock['cases']),complete=len(rows),arms={},rows=rows)
for m in lock['modes']:
    a=[r['arms'][m]for r in rows];res['arms'][m]=dict(success=sum(x['success'] for x in a),steps=sum(x['steps']for x in a),queries=sum(x['calls']for x in a))
out=root/'summary.json';tmp=out.with_suffix('.part');tmp.write_text(json.dumps(res,indent=2));tmp.replace(out)
