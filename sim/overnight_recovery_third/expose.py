"""Validate producer bytes and materialize only causal mathematical inputs for gate fitting."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from register import sha,dump
def expose(root):
    reg=json.loads((root/'protocol.json').read_text());rows=[json.loads(x) for x in (root/'cases.jsonl').read_text().splitlines()]
    yes={};allowed=('rgb','wrist','q','prev','ticks','instruction','id','decision')
    for r in rows:
        k=r['id'];p=root/'prefix'/(k+'.npz');c=root/'receipts'/(k+'_prefix.json')
        if not(p.is_file() and c.is_file()):continue
        record=json.loads(c.read_text());digest=sha(p);assert digest==record['sensor_sha']
        dest=root/'exposed'/(k+'.npz')
        if not dest.is_file():
            with np.load(p) as f:
                v={key:f[key] for key in allowed};d=int(v['decision'])
                assert v['rgb'].shape==v['wrist'].shape==(20,128,128,3) and v['q'].shape==(20,8) and v['prev'].shape==(20,7)
                assert np.array_equal(v['ticks'],np.arange(d-19,d+1)) and str(v['id'])==k and str(f['initial'])==record['initial']
            temp=dest.with_suffix('.part')
            with temp.open('wb') as o:np.savez_compressed(o,**v)
            temp.replace(dest)
        yes[k]=digest
    if len(yes)==reg['observations'] and not (root/'prefix_verified.json').is_file():
        dump(root/'prefix_verified.json',dict(cases=len(yes),layout=reg['layout'],protocol=sha(root/'protocol.json'),matched_raw_sensor_sha256=yes,
            exposed_sha256={p.name:sha(p) for p in sorted((root/'exposed').glob('*.npz'))},fields=allowed,frames=20))
if __name__=='__main__':expose(Path(sys.argv[1]))
