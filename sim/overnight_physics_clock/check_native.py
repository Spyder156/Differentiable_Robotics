"""Exercise both native sensors and show the effect of a true applied force before collection."""
import json,sys
from pathlib import Path
import numpy as np
from natural import Sim
from forks import op
from records import external,perturbation

root=Path(sys.argv[1])
case=next(c for c in json.loads((root/'protocol.json').read_text())['cases'] if c['condition']=='force')
sim=Sim(port=24911,server=str(root/'code/server.py'),log=str(root/'smoke_sim.log'))
try:
    series=[];weights=[];starts=[]
    for mode in ('clean','force'):
        c=dict(case,condition=mode);obs=sim.fresh_reset(c['suite'],c['task'],c['init'])
        starts.append(sim.fingerprint());rate=op(sim,'control_frequency');xyz=[]
        for t in range(64):
            external(c,sim,t);coord=op(sim,'read_target');xyz.append(coord['position']);weights.append(coord['mass'])
            obs.update(sim.step(np.zeros(7)))
        comp=op(sim,'finished_components');assert len(comp['history'])==65
        series.append(np.asarray(xyz))
    onset,_=perturbation(case);diff=np.linalg.norm(series[0]-series[1],axis=1)
    assert len(set(starts))==1 and np.max(diff[:onset+1])<1e-7 and np.max(diff[onset+1:])>1e-4,(onset,diff.max())
    print(json.dumps(dict(case=case['id'],force_onset=onset,rate=rate,mass=weights[0],max_displacement_m=diff.max(),prefix_identical=True)))
finally:sim.close()
