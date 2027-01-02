"""Independently bind the measured 512-dimensional ACT path to its native commands and cameras."""
from pathlib import Path
import numpy as np
from score import DEFAULT,read,sha,save
def verify(root):
    folder=root/'profiles/geometry_trace';summary=[]
    for role in ('held','geometry_fixed10'):
        for cid in ('spatial_t00_i17','spatial_t00_i43'):
            src=root/'runs'/role/'geometry_return/40000'/(cid+'.npz');tp=folder/role/(cid+'.npz')
            a=read(src.with_suffix('.json'));t=read(tp.with_suffix('.json'));assert sha(src)==t['raw_sha256']==a['raw_sha256'] and sha(tp)==t['trace_sha256']
            assert t['checkpoint_sha256']==a['checkpoint_sha256'] and t['initial_sha256']==a['initial_sha256'] and t['sensors_sha256']==a['sensors_sha256']
            with np.load(tp) as z,np.load(src) as raw:
                ticks=z['ticks'];n=a['controls'];state=z['states3'];turn=z['signed_turn'];cut=z['cut']
                assert state.shape==(n,3,512) and turn.shape==(n,512) and np.array_equal(ticks,np.arange(n)) and np.array_equal(state[:,-1],z['current_state'])
                for mine,theirs in [('cut','renew'),('launch','launch'),('action','action'),('q','realq'),('due','due'),('optional','optional'),('age','age'),('left','left')]:
                    assert np.array_equal(z[mine],raw[theirs]),(cid,mine)
                assert np.array_equal(z['optional'],np.isfinite(z['hazard_logit']))
                u=state[:,1]-state[:,0];v=state[:,2]-state[:,1];a1=np.linalg.norm(u,axis=-1);a2=np.linalg.norm(v,axis=-1)
                d=(v/np.maximum(a2[:,None],1e-12)-u/np.maximum(a1[:,None],1e-12))*((a1>1e-6)&(a2>1e-6))[:,None]
                err=float(np.abs(d-turn).max());assert err<1e-5
                frames=z['rgb'];ft=z['camera_ticks'];assert frames.shape==(len(ft),2,256,256,3) and ft[0]==0 and ft[-1]==n and np.all(np.diff(ft)<=5)
                assert set(raw['launch']).issubset(set(ft))
                for j,tick in enumerate(raw['film_ticks']):
                    if tick in ft:
                        cams=frames[np.flatnonzero(ft==tick)[0]]
                        assert np.array_equal(raw['film'][j],np.concatenate((cams[0,::4,::4],cams[1,::4,::4]),axis=1))
                shared=float(np.max(np.abs(state[1:,:2]-state[:-1,1:])))
                summary.append(dict(case=cid,role=role,ticks=n,openings=len(raw['launch']),elective=int(z['optional'].sum()),stereo_frames=len(ft),max_turn_reconstruction_error=err,max_shared_emission_difference=shared,trace_sha=t['trace_sha256'],raw_sha=t['raw_sha256']))
    save(folder/'verified.json',dict(traces=4,rows=summary,reset_preflight=sha(root/'profiles/geometry_capture_preflight.json')))
if __name__=='__main__':verify(DEFAULT)
