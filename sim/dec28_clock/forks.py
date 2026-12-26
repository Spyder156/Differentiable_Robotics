"""Execute two real futures for both versions of an otherwise identical pre-issued plan."""
import argparse
import json
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
from natural import Sim,case_name,digest,infer,seed_at


def op(sim,cmd,**kwargs):
    sim._send({'cmd':cmd,**kwargs})
    return sim._recv()


def emit(path,**fields):
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:np.savez_compressed(f,**fields)
    tmp.replace(path)


def token(obs):
    return obs['img'][::2,::2].copy(),obs['wrist'][::2,::2].copy(),obs['state'].copy()


def fresh(sim,case):
    return sim.fresh_reset(case['suite'],case['task'],case['init'])


def prefix(root,case,sim,conn):
    path=root/(case_name(case)+'.npz')
    if path.exists():return
    obs=fresh(sim,case);start=sim.fingerprint();name=obs['task'];mx=obs['max_steps'];z=op(sim,'target_origin')
    cameras=[];wrists=[];robot=[];past=[];issued=[];traces=[];horizons=[];motions=[];cuts=[]
    step=0;found=False;ended=False;prev=np.zeros(7,np.float32)
    while True:
        q=op(sim,'approach_probe',z=z)
        found=(q['xy']<.14 and -.01<q['gap']<.20 and abs(q['height'])<.02 and step>=10)
        stop=found or step>=60
        issue_img=obs['img'].copy();issue_wrist=obs['wrist'].copy();issue_state=obs['state'].copy()
        result=infer(conn,obs,seed_at(case,len(cuts),'fork'))
        cuts.append(step);issued.append(result['plan']);traces.append(result['profile']);horizons.append(result['k']);motions.append(result['motion'])
        for j in range(2 if stop else 10):
            a,b,c=token(obs);cameras.append(a);wrists.append(b);robot.append(c)
            prev=result['plan'][j].copy();past.append(prev);obs.update(sim.step(prev));step+=1
            if obs['done']:ended=True;break
        if stop or ended:break
    a,b,c=token(obs);cameras.append(a);wrists.append(b);robot.append(c)
    emit(path,**case,name=name,max_steps=mx,initial=start,at=step,eligible=found,ended=ended,query=np.array(cuts),plan=issued,
         issue_rgb=issue_img,issue_wrist=issue_wrist,issue_state=issue_state,profile=traces,geo=horizons,motion=motions,action=past,rgb=cameras,wrist=wrists,state=robot,pre=sim.fingerprint(),cam=digest(obs))


def branch(root,prefix_path,case,sim,conn,disturb,early):
    trial=case_name(case)+f"_s{int(bool(disturb))}_{'early' if early else 'late'}"
    path=root/(trial+'.npz')
    if path.exists():return
    with np.load(prefix_path) as p:
        obs=fresh(sim,case);assert sim.fingerprint()==str(p['initial'])
        for a in p['action']:obs.update(sim.step(a))
        if sim.fingerprint()!=str(p['pre']) or digest(obs)!=str(p['cam']):raise ValueError('Different pre-issued physical state')
        t0=int(p['at']);base=int(p['query'][-1]);done=bool(p['ended']);cut=base+(2 if early else 10)
        original=p['plan'][-1];ncall=len(p['query'])
    meta={}
    if not done:
        shifted=op(sim,'move_subject',amount=disturb,seed=seed_at(case,0,'offset'))
        meta=shifted.pop('intervention');obs.update(shifted)
    post=sim.fingerprint();decision_img=obs['img'].copy();decision_wrist=obs['wrist'].copy();rgb,wrist,state=token(obs);frames=[rgb];wrists=[wrist];ts=[t0];applied=[];states=[];queries=[];plans=[]
    branch_origin=base+12;plan=original;last=base
    if not done:
        for t in range(t0,obs['max_steps']):
            if t==cut or (t>=branch_origin and (t-branch_origin)%8==0):
                ix=ncall+len(queries)
                plan=infer(conn,obs,seed_at(case,ix,'fork'))['plan'];last=t;queries.append(t);plans.append(plan)
            if t-last>=10:raise ValueError('Active plan expired')
            a=plan[t-last].copy();states.append(obs['state']);applied.append(a);obs.update(sim.step(a))
            if (t+1-t0)%10==0:fr,wr,_=token(obs);frames.append(fr);wrists.append(wr);ts.append(t+1)
            if obs['done']:break
    n=t0+len(applied);fr,wr,_=token(obs);frames.append(fr);wrists.append(wr);ts.append(n)
    emit(path,**case,eligible=not done,post=post,meta=json.dumps(meta),success=bool(obs.get('success',False)),n=n,
         action=np.asarray(applied),state=np.asarray(states),queries=np.asarray(queries,dtype=int),plans=np.asarray(plans),at=t0,
         rgb=frames,wrist=wrists,ticks=ts,decision_q=state,decision_rgb=decision_img,decision_wrist=decision_wrist)
    print(trial,int(obs.get('success',False)),n,flush=True)


def run(root,socket,server,phase):
    spec=json.loads((root/'protocol.json').read_text());prefixes=root/'prefixes';prefixes.mkdir(exist_ok=True)
    sim=Sim(port=21614,server=str(server),log=str(root/'fork_sim.log'))
    try:
        with Client(socket,family='AF_UNIX') as conn:
            for part in (['train','val','test'] if phase=='forks' else [phase]):
                folder=root/('branches_'+part);folder.mkdir(exist_ok=True)
                for case in spec['forks'][part]:
                    prefix(prefixes,case,sim,conn)
                    for d in spec['shock_offsets_m']:
                        for e in (False,True):
                            branch(folder,prefixes/(case_name(case)+'.npz'),case,sim,conn,d,e)
            conn.send(None)
    finally:sim.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('socket');p.add_argument('server',type=Path);p.add_argument('phase')
    a=p.parse_args();run(a.root,a.socket,a.server,a.phase)
