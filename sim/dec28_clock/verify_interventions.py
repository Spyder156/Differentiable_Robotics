"""Verify free-object displacement and deterministic sham images on separate debug starts."""
import json
from pathlib import Path
import sys
import numpy as np
from forks import op
from natural import Sim,digest


def run(root):
    proto=json.loads((root/'protocol.json').read_text());tasks=sorted({(c['suite'],c['task']) for s in proto['forks'].values() for c in s})
    sim=Sim(port=21634,server=str(root/'code/server.py'),log=str(root/'intervention_sim.log'));rows=[]
    try:
        for suite,task in tasks:
            obs=sim.fresh_reset(suite,task,41)
            height=op(sim,'target_origin')
            q=op(sim,'approach_probe',z=height)
            baseline=digest(obs)
            sham=op(sim,'move_subject',amount=0.,seed=641)
            after=op(sim,'move_subject',amount=.065,seed=641)
            delta=float(np.mean(np.abs(after['img'].astype(float)-sham['img'])))
            if not np.isclose(after['intervention']['amount'],.065,atol=1e-9) or delta<=0:raise ValueError('Intervention failed')
            rows.append(dict(suite=suite,task=task,object=q['target'],sham_same=baseline==digest(sham),pixel_abs=delta,
                             sham_camera_abs=float(np.abs(obs['img'].astype(float)-sham['img']).mean()),
                             sham_robot_max=float(np.abs(obs['state']-sham['state']).max()),
                             shifted_robot_max=float(np.abs(after['state']-sham['state']).max())))
            print(suite,task,rows[-1]['sham_same'],round(delta,4),flush=True)
    finally:sim.close()
    (root/'intervention_check.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
