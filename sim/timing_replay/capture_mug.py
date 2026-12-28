"""Capture the five branches only when they match the first study's physical witnesses."""
import sys
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import collect

sys.path.insert(0,'/workspace/aktok/grasp_branch/code')
import generate

root=Path(sys.argv[1])
branches=[]
branch=generate.branch
def capture(env,*args,**kwargs):
    output=branch(env,*args,**kwargs)
    branches.append(np.stack(env.frames))
    return output

def verify(key,kind,**data):
    with np.load(root/(key+'_'+kind+'.npz')) as ref:
        assert all(np.array_equal(val,ref[k]) for k,val in data.items())
        if kind=='outcomes':
            for frames,recorded in zip(branches,ref['frames']):
                ix=np.linspace(0,len(frames)-1,12,dtype=int)[::3]
                assert np.array_equal(frames[ix],recorded)
            np.savez_compressed(root/(key+'_dense.npz'),**{'rgb'+str(i):v for i,v in enumerate(branches)},
                hashes=ref['native_hashes'])
            branches.clear()

if __name__=='__main__':
    cases=json.loads((root/'protocol.json').read_text())['cases']
    selected=['new_task_g04_r3','new_task_g00_r3']
    plan=root/'selected.json'
    plan.write_text(json.dumps(dict(cases=[c for c in cases if c['key'] in selected])))
    generate.branch=capture
    collect.emit=verify
    collect.collect(SimpleNamespace(file=plan,skip=''))
