"""Measure the physical consequence of the first timing disagreement in actual paired trials."""
from pathlib import Path
import json
import numpy as np

def measure(a,b):
    with np.load(a) as x,np.load(b) as y:
        assert np.array_equal(x['initial_sensors'],y['initial_sensors'])
        n=min(int(x['steps']),int(y['steps']))
        difference=sorted(t for t in set(x['cuts'])^set(y['cuts']) if t<n)
        r=dict(case=a.stem,task=str(x['instruction']),outcome=[int(x['success']),int(y['success'])])
        if not difference:return r
        t=int(difference[0]);ax=x['action'];ay=y['action'];qx=x['robot'];qy=y['robot']
        r.update(first_tick=t,prefix_actions_identical=bool(np.array_equal(ax[:t],ay[:t])),
              prefix_xyz_max_mm=float(np.max(np.linalg.norm(qx[:t+1,:3]-qy[:t+1,:3],axis=1))*1000))
        r['after']={}
        for h in (1,4,8,24,60):
            if t+h>=n:continue
            key=str(h);ix=t+h
            jaw_x=abs(qx[ix,6]-qx[ix,7]);jaw_y=abs(qy[ix,6]-qy[ix,7])
            r['after'][key]=dict(hand_mm=float(1000*np.linalg.norm(qx[ix,:3]-qy[ix,:3])),
                measured_gap_mm=float(1000*abs(jaw_x-jaw_y)),
                motor_rms=float(np.sqrt(np.mean((ax[t:ix]-ay[t:ix])**2))),
                gripper_command_sign_changed=bool(np.any((ax[t:ix,6]>0)!=(ay[t:ix,6]>0))))
            if len(x['target_xyz'])>ix and len(y['target_xyz'])>ix:
                r['after'][key]['object_mm']=float(1000*np.linalg.norm(x['target_xyz'][ix]-y['target_xyz'][ix]))
        return r

def run(root):
    spec={'rollout':48,'replication':50};results={}
    for folder,size in spec.items():
        a=root/folder/'prefix_turn';b=root/folder/'prefix_direct'
        files=sorted(f for f in a.glob('*.npz') if (b/f.name).exists())
        if len(files)!=size:continue
        rows=[measure(f,b/f.name) for f in files]
        changed=[r for r in rows if 'after' in r]
        info={}
        for h in (1,4,8,24,60):
            hs=[r['after'][str(h)] for r in changed if str(h) in r['after']]
            if not hs:continue
            obj=[v['object_mm'] for v in hs if 'object_mm' in v]
            info[str(h)]=dict(starts=len(hs),median_hand_mm=float(np.median([z['hand_mm'] for z in hs])),
                median_gap_mm=float(np.median([z['measured_gap_mm'] for z in hs])),
                motor_rms_median=float(np.median([z['motor_rms'] for z in hs])),
                gripper_disagreements=sum(v['gripper_command_sign_changed'] for v in hs),
                median_object_mm=float(np.median(obj)) if obj else None,objects=len(obj))
        results[folder]=dict(n=len(rows),timing_disagreements=len(changed),prefix_actions_identical=sum(r['prefix_actions_identical'] for r in changed),
            prefix_maximum_hand_mm=max((r['prefix_xyz_max_mm'] for r in changed),default=0),horizons=info,rows=rows)
    if results:
        p=root/'first_timing_change.json';q=p.with_suffix('.part');q.write_text(json.dumps(results,indent=2));q.replace(p)
    return results

if __name__=='__main__':
    import sys
    d=run(Path(sys.argv[1]))
    for k,v in d.items():print(k,{name:value for name,value in v.items() if name!='rows'})

