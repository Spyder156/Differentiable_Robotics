"""Compare the three preregistered stock-anchor references across GPU architectures."""
import argparse
import json
from pathlib import Path
import numpy as np


def compare(first,second):
    rows=[]
    for suite in ('spatial','object','goal'):
        name=f'{suite}_t00_i00'
        meta=[json.loads((p/'rows'/(name+'.json')).read_text()) for p in (first,second)]
        if meta[0]['weights_sha256']!=meta[1]['weights_sha256']:
            raise ValueError('Cross-device sentinel requires identical policy weights')
        with np.load(first/'traces'/(name+'.npz')) as a,np.load(second/'traces'/(name+'.npz')) as b:
            rgb=np.abs(a['rgb'][0].astype(float)-b['rgb'][0])
            rows.append(dict(suite=suite,task=0,init=0,device=[m['gpu_name'] for m in meta],
                success=[m['success'] for m in meta],steps=[m['steps'] for m in meta],
                initial_state_linf=float(np.max(np.abs(a['state'][0]-b['state'][0]))),
                initial_camera_mae=float(rgb.mean()),initial_camera_equal=bool(np.array_equal(a['rgb'][0],b['rgb'][0])),
                first_action_linf=float(np.max(np.abs(a['action'][0]-b['action'][0])))))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('first',type=Path);p.add_argument('second',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();rows=compare(a.first,a.second);a.out.write_text(json.dumps(rows,indent=2));print(rows)
