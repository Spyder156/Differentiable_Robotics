"""Summarize measured movement and scheduling without inferring target contact from hand motion."""
from pathlib import Path
import sys,json
import numpy as np
from data import dump
def run(root):
    out={}
    for folder in sorted((root/'native').glob('*')):
        rows=[];hist={};gaps=[];moved=[]
        for p in sorted(folder.glob('*.json')):
            r=json.loads(p.read_text())
            if r['task'] not in (0,4) or r['init'] not in (24,41):continue
            npz=p.with_suffix('.npz')
            if not npz.exists():continue
            with np.load(npz) as d:
                q=np.vstack((d['q'],d['end_q']));action=d['actions'];launch=d['launch']
            grip=action[:,6]>0;step=np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1)
            num=len(action);duration=r['n_steps'];align=np.arange(0,duration,10)
            for k in range(duration//60):
                inside=launch[(launch>=60*k)&(launch<60*(k+1))]-60*k
                counts=(np.bincount(inside//20,minlength=3)).tolist();key='/'.join(map(str,counts));hist[key]=hist.get(key,0)+1
                gaps.extend(np.diff(np.r_[inside,60]).tolist());moved.append(not np.array_equal(inside,np.arange(0,60,10)))
            rows.append((1000*step.sum(),1000*np.linalg.norm(q[-1,:3]-q[0,:3]),np.count_nonzero(grip[1:]!=grip[:-1]),round(100*len(np.setdiff1d(launch,align))/len(launch),4)))
        if len(rows)==16:
            x=np.asarray(rows)
            out[folder.name]=dict(median_ee_traveled_mm=float(np.median(x[:,0])),median_ee_displacement_mm=float(np.median(x[:,1])),median_gripper_switches=float(np.median(x[:,2])),median_nonperiodic_query_percent=float(np.median(x[:,3])),complete_blocks=len(moved),different_from_fixed_blocks=int(sum(moved)),block_20_occupancy=hist,gap_median=float(np.median(gaps)),gap_range=[int(min(gaps)),int(max(gaps))])
    dump(root/'motion.json',out)
if __name__=='__main__':run(Path(sys.argv[1]))
