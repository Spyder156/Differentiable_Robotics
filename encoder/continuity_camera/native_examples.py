"""Expose each independent native scene's measured and camera-estimated movement in physical units."""
import json
from pathlib import Path
import numpy as np

def chart(root,names,split):
    meta=split['native'];first=next(iter(names))
    values={};prior=None;truth=None;ids=None
    for mode in names:
        rows=[];cond=[]
        for s in (11,22,33):
            with np.load(root/'physical'/f'{mode}_{s}_exact.npz') as data:
                indices=data['indices'];mask=np.array([meta[i]['part']=='test' for i in indices]);active=indices[mask]
                if ids is None:ids=active;prior=data['source_command_mean'];truth=data['truth'][mask]
                assert np.array_equal(ids,active) and np.array_equal(truth,data['truth'][mask])
                rows.append(data['absolute'][mask,0,:,:,7:].astype(np.float32));cond.append(data['conditional'][mask,0].astype(np.float32))
        values[mode]=dict(image=np.mean(rows,axis=0).round(2).tolist(),command=np.mean(cond,axis=0).round(2).tolist())
    payload=dict(scenes=[meta[i]['key'] for i in ids],truth=truth.round(2).tolist(),means=prior.round(2).tolist(),predicted=values,names=names)
    (root/'native_examples.json').write_text(json.dumps(payload,separators=(',',':')))
    return (Path(__file__).parent/'native_examples.html').read_text().replace('NATIVE_EXAMPLE_DATA',json.dumps(payload,separators=(',',':')))

