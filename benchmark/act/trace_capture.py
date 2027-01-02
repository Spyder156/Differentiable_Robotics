"""Read-only capture of actual causal ACT emissions from a preselected native trajectory."""
import hashlib,json
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from fit import R,dump,sha
CASES={'spatial_t00_i17','spatial_t00_i43'}
ROLES={'held','geometry_fixed10'}
def active(trace,role,stage):
    return stage==2 and role in ROLES and trace['case']['id'] in CASES
def record(trace,points,tick):
    cache=trace.setdefault('_capture',dict(ticks=[],states=[],turns=[],logits=[],stereo=[],camera_ticks=[]))
    u=points[:,1]-points[:,0];v=points[:,2]-points[:,1]
    direction=(F.normalize(v,dim=-1)-F.normalize(u,dim=-1))*((u.norm(dim=-1)>1e-6)&(v.norm(dim=-1)>1e-6))[:,None]
    cache['ticks'].append(tick);cache['states'].append(points[0].detach().float().cpu().numpy().copy())
    cache['turns'].append(direction[0].detach().float().cpu().numpy().copy());cache['logits'].append(np.nan)
def camera(trace,tick):
    if '_capture' in trace and (tick%5==0 or trace['renew'][-1]):
        z=trace['_capture'];obs=trace['obs'];z['camera_ticks'].append(tick);z['stereo'].append(np.stack((obs['img'],obs['wrist'])))
def save_trace(x,role,path):
    if '_capture' not in x:return
    z=x['_capture'];role_dir=R/'profiles/geometry_trace'/role;role_dir.mkdir(parents=True,exist_ok=True)
    cid=x['case']['id'];save=role_dir/(cid+'.npz');r=json.loads(path.with_suffix('.json').read_text());n=r['controls']
    st=np.asarray(z['states'],'f');ticks=np.asarray(z['ticks']);assert st.shape==(n,3,512) and np.array_equal(ticks,np.arange(n))
    logits=np.asarray(z['logits'],'f');assert np.array_equal(np.isfinite(logits),x['optional'])
    z['camera_ticks'].append(n);z['stereo'].append(np.stack((x['obs']['img'],x['obs']['wrist'])))
    info=dict(ticks=ticks,states3=st,current_state=st[:,-1],signed_turn=np.asarray(z['turns'],'f'),cut=np.asarray(x['renew'],bool),launch=np.asarray(x['launch']),
              action=np.asarray(x['action'],'f'),q=np.asarray(x['realq'],'f'),optional=np.asarray(x['optional'],bool),hazard_logit=logits,due=np.asarray(x['due'],'f'),
              age=np.asarray(x['age']),left=np.asarray(x['left']),camera_ticks=np.asarray(z['camera_ticks']),rgb=np.asarray(z['stereo'],dtype='u1'))
    with save.with_suffix('.part').open('wb') as f:np.savez_compressed(f,**info)
    save.with_suffix('.part').replace(save)
    dump(save.with_suffix('.json'),dict(case_id=cid,role=role,controls=n,success=r['success'],scope='Read-only capture of original causal tensors and native observations; signed_turn is descriptive on forced steps and all fixed10 steps.',
        raw_sha256=r['raw_sha256'],trace_sha256=sha(save),checkpoint_sha256=r['checkpoint_sha256'],initial_sha256=r['initial_sha256'],sensors_sha256=r['sensors_sha256']))


def preflight(cases,engines,pool):
    records=[]
    def verify(pair):
        sim,c=pair;obs=sim.fresh_reset(c['suite'],c['task'],c['layout'])
        sig=sim.fingerprint();sensors=hashlib.sha256(obs['img'].tobytes()+obs['wrist'].tobytes()).hexdigest()
        previous=json.loads((R/'runs/held/native/10000'/(c['id']+'.json')).read_text())
        return dict(id=c['id'],physics=sig,stereo=sensors,exact=(sig==previous['initial_sha256'] and sensors==previous['sensors_sha256']))
    for i in range(0,len(cases),len(engines)):
        records+=list(pool.map(verify,zip(engines,cases[i:i+len(engines)])))
    dump(R/'profiles/geometry_capture_preflight.json',dict(n=len(records),exact=sum(x['exact'] for x in records),records=records))
    assert all(v['exact'] for v in records),'capture engines cannot replace primary until all original initial physics and stereo agree'
