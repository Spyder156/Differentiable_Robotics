"""Collection of verified native histories and counterfactual motor continuations."""
import argparse,hashlib,json
from pathlib import Path
from multiprocessing.connection import Client
import numpy as np
import torch

from natural import Sim,digest,infer,seed_at
from forks import emit,op
from camera import Camera

def read(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,obj):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)

def load_camera(root):
    cam=Camera()
    with np.load(root/'new_language.npz') as z:
        for text,row,mask in zip(z['sentences'],z['tokens'],z['mask']):
            key=cam.clean(text);v=row[mask].mean(0)
            if key not in cam.ids:
                cam.ids[key]=len(cam.words);cam.words=np.concatenate([cam.words,v[None]])
            else:assert np.allclose(cam.words[cam.ids[key]],v,atol=.005)
    return cam

def perturbation(case):
    rng=np.random.default_rng(seed_at(case,0,'physics-force'))
    phi=rng.uniform(-np.pi,np.pi)
    tick=int(rng.choice([24,36,48]))
    return tick,(14*np.array([np.cos(phi),np.sin(phi),0])).tolist()

def external(case,sim,t):
    if case['condition']!='force':return
    tick,a=perturbation(case)
    if t==tick or t==tick+3:op(sim,'force_target',acceleration=a if t==tick else [0.,0.,0.])

def plan(conn,obs,case,ordinal):
    return infer(conn,obs,seed_at(case,ordinal,'physics-motor'))

def choose(times,n,case):
    yes=np.flatnonzero(np.asarray(times)+10<n)
    if not len(yes):return np.empty(0,int)
    target=min(4,len(yes));pct=np.linspace(.12,.88,target)
    inds=[]
    for j,v in enumerate(np.round(np.quantile(np.arange(len(yes)),pct)).astype(int)):
        inds.append(int(np.clip(v,inds[-1]+1 if inds else 0,len(yes)-target+j)))
    if case['condition']=='force':
        k=int(np.argmin(np.abs(np.asarray(times)[yes]-(perturbation(case)[0]+2))))
        if k not in inds:inds[int(np.argmin(np.abs(np.array(inds)-k)))]=k
    return yes[np.sort(inds)]

def encode(cam,images):
    return np.concatenate([cam.encode(images[i:i+8]) for i in range(0,len(images),8)]).astype('float16')

def reference(root,c,sim,conn,cam):
    file=root/'reference'/(c['id']+'.npz')
    if file.exists():return
    obs=sim.fresh_reset(c['suite'],c['task'],c['init'])
    assert obs['task'].lower().strip()==c['instruction'].lower().strip()
    start=sim.fingerprint();rate=op(sim,'control_frequency');images=[];wrist=[];q=[];action=[];plans=[];cuts=[];states=[];times=[];xyz=[]
    for t in range(obs['max_steps']):
        external(c,sim,t)
        images.append(obs['img'][::2,::2].copy());q.append(obs['state'].copy())
        if t%4==0:wrist.append(obs['wrist'][::2,::2].copy())
        if c['condition']=='force':xyz.append(op(sim,'read_target')['position'])
        if t%6==0:
            plans.append(plan(conn,obs,c,len(cuts))['plan']);cuts.append(t)
        if t%12==2:times.append(t);states.append(sim.fingerprint())
        u=plans[-1][t-cuts[-1]].copy();action.append(u);obs.update(sim.step(u))
        if obs['done']:break
    n=len(action);images.append(obs['img'][::2,::2].copy());q.append(obs['state'].copy())
    comp=op(sim,'finished_components')
    assert len(comp['history'])==n+1 and bool(obs['success'])==all(comp['history'][-1])
    emit(file,**c,fingerprint=start,rate=rate,images=np.stack(images),wrist=wrist,q=q,z=encode(cam,images),
        language=cam.words[cam.ids[cam.clean(obs['task'])]],action=action,cuts=cuts,plans=plans,times=times,states=states,
        chosen=choose(times,n,c),target_xyz=xyz,clauses=json.dumps(comp['labels']),history=np.asarray(comp['history'],bool),
        horizon=obs['max_steps'],success=bool(obs['success']))
    print('reference',c['id'],n,int(obs['success']),flush=True)

def fork(root,c,sim,conn,cam,selected=None,repeat=0):
    key=c['id'];r=read(root/'reference'/(key+'.npz'))
    for ix in (r['chosen'] if selected is None else selected):
        s=int(r['times'][ix]);anchor=s-2
        for early in [False,True]:
            suffix=f'_r{repeat}' if repeat else ''
            path=root/'forks'/f'{key}_at{s}_e{int(early)}{suffix}.npz'
            if path.exists():continue
            obs=sim.fresh_reset(c['suite'],c['task'],c['init'])
            assert sim.fingerprint()==str(r['fingerprint'])
            for t,u in enumerate(r['action'][:s]):
                external(c,sim,t);obs.update(sim.step(u))
            external(c,sim,s);sig=sim.fingerprint()
            assert sig==str(r['states'][ix]),(key,s,'physical prefix')
            num=int((r['cuts']<=anchor).sum());p=r['plans'][num-1];launch=anchor;choice=s if early else anchor+10
            moves=[];qs=[obs['state'].copy()];visual=[obs['img'][::2,::2].copy()];issued=[]
            for t in range(s,int(r['horizon'])):
                if t!=s:external(c,sim,t)
                if t==choice or (t>=anchor+12 and (t-anchor)%6==0):
                    stream='physics-motor' if not repeat else f'physics-repeat-{repeat}'
                    p=infer(conn,obs,seed_at(c,num+len(issued),stream))['plan'];launch=t;issued.append(t)
                u=p[t-launch].copy();moves.append(u);obs.update(sim.step(u))
                if t-s<16:
                    qs.append(obs['state'].copy());visual.append(obs['img'][::2,::2].copy())
                if obs['done']:break
            comp=op(sim,'finished_components');h=np.asarray(comp['history'],bool)
            assert np.array_equal(h[:s+1],r['history'][:s+1])
            assert bool(obs['success'])==bool(h[-1].all())
            end=s+len(moves);horizon=int(r['horizon'])
            padded=np.pad(h[s+1:],((0,horizon-end),(0,0)),mode='edge')
            utility=.70*bool(obs['success'])+.20*padded.mean()+.10*(1-end/horizon)
            emit(path,case=key,tick=s,start=sig,early=early,action=moves,issued=issued,q=qs,z=encode(cam,visual),
                rgb=np.stack(visual)[::4],history=h[s:],success=bool(obs['success']),end=end,utility=utility)
    print('forks',key,flush=True)

def run(root,socket,server,phase,shard,shards):
    spec=json.loads((root/'protocol.json').read_text())
    cam=load_camera(root);torch.set_num_threads(2)
    for folder in ('reference','forks'):(root/folder).mkdir(exist_ok=True)
    sim=Sim(port=23401+shard,server=str(server),log=str(root/f'sim_{shard}.log'))
    cases=[c for c in spec['cases'] if c['split'] in ('train','val')][shard::shards]
    try:
        with Client(socket,family='AF_UNIX') as conn:
            for c in cases:reference(root,c,sim,conn,cam)
            if phase=='all':
                for c in cases:fork(root,c,sim,conn,cam)
            conn.send(None)
    finally:sim.close()
    (root/f'{phase}_{shard}.complete').write_text('Native cases complete.\n')

if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),sys.argv[4],int(sys.argv[5]),int(sys.argv[6]))
