"""Apply previous frozen indexed, nonvisual, and generic controls on the new held layouts."""
from pathlib import Path
import json,sys
import fit
from generic import generic_batch,BaseModel,base_batch
import numpy as np
root=Path(sys.argv[1]);extra=root/'extra';files=sorted((extra/'inputs').glob('*.npz'));assert len(files)==48
rows=fit.read(files)
for p,r in zip(files,rows):
    with np.load(extra/'generic'/p.name) as f:r.update({k:f[k]for k in f.files})
out={}
for mode in ['geometry','scalar','vision','proprio','width','blind','grid_geometry','grid_scalar','dino_geometry','dino_scalar']:
    if '_' in mode:
        fit.batch=generic_batch
        class Generic(BaseModel):
            def __init__(self,d,m):super().__init__(d,m.split('_')[-1])
        fit.Model=Generic
    (extra/(mode+'.pt')).write_bytes((root/(mode+'.pt')).read_bytes())
    out[mode]=fit.evaluate(extra,mode,rows,'cuda')
    (extra/(mode+'_chronology.npz')).replace(extra/(mode+'_fresh_chronology.npz'))
(extra/'original_on_fresh.json').write_text(json.dumps(out,indent=2))
