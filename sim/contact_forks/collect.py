"""Execute both native futures at the first gripper transition predicted by the motor."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import torch

from native_anchor import AnchorAssets
from sim_client import Sim


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed(key, ordinal):
    return int.from_bytes(hashlib.sha256(f'outcome-clock/{key}/{ordinal}'.encode()).digest()[:8],'little')


def register(root):
    original=json.loads((root/'uniform_protocol.json').read_text())
    novel=json.loads((root/'novel_protocol.json').read_text())
    code=root/'code'
    spec=dict(pairs=original['pairs'],modes=['geometry','free','fixed8'],utility=original['utility'],
              native_panel=novel['native_panel'],instructions=novel['instructions'],
              uniform_protocol=sha(root/'uniform_protocol.json'),novel_protocol=sha(root/'novel_protocol.json'),
              source={n:sha(code/n) for n in ('README.md','collect.py','branch_fit.py','deploy.py','compare.py')})
    payload=json.dumps(spec,sort_keys=True)
    path=root/'protocol.json'
    if path.exists() and path.read_text()!=payload:
        raise ValueError('Contact-fork registration changed')
    path.write_text(payload)
    return spec


def has_transition(plan, previous):
    signs=np.r_[previous[-1],plan[:,-1]]>0
    indices=np.flatnonzero(signs[1:]!=signs[:-1])
    return int(indices[0]) if len(indices) else -1


def plan_at(conn,obs,key,ordinal):
    conn.send(dict(img=obs['img'],wrist=obs['wrist'],state=obs['state'],task=obs['task'],seed=seed(key,ordinal)))
    plan=conn.recv()
    if plan.shape!=(10,7) or not np.isfinite(plan).all():
        raise ValueError('Invalid released motor plan')
    return plan


def run_pair(row,sims,worker,pool,assets):
    key=row['key']
    obs=list(pool.map(lambda s:s.fresh_reset(row['suite'],row['task'],row['init']),sims))
    sig=list(pool.map(lambda s:s.fingerprint(),sims))
    if len(set(sig))!=1:raise ValueError('Different reset physics')
    visual=assets.state(assets.task_id(obs[0]['task']))
    horizon=obs[0]['max_steps']
    history=[];frames=[];before=[];unused=[];digest='';first_plan=None
    base=None;reason='finished';transition=-1
    arms=[dict(cuts=[],actions=[],plan=None,next=0,previous=np.zeros(7,np.float32),won=False,end=None) for _ in sims]
    active=[0,1]
    for t in range(horizon):
        if not active:break
        common=base is None or t<=base+6
        if common:
            if len(active)!=2 or any(not np.array_equal(obs[0][k],obs[1][k]) for k in ('img','state')):
                raise ValueError(f'Common external observation differs at {key}/{t}')
            if not np.array_equal(obs[0]['wrist'],obs[1]['wrist']):
                if t==arms[0]['next'] or t==arms[1]['next'] or (base is not None and t==base+6):
                    raise ValueError(f'Observed wrist differs at {key}/{t}')
                diff=np.abs(obs[0]['wrist'].astype(np.int16)-obs[1]['wrist'].astype(np.int16))
                unused.append((t,int(np.any(diff,axis=-1).sum()),int(diff.max())))
            z=visual.observe(assets.vision_batch([obs[0]['img']])[0])
            history=(history+[np.r_[z.cpu().numpy(),obs[0]['state'],arms[0]['previous']].astype(np.float32)])[-16:]
            frames=(frames+[(t,obs[0]['img'][::2,::2].copy())])[-10:]
            if base is not None and t==base+6:
                at_fork=list(pool.map(lambda s:s.fingerprint(),sims))
                if len(set(at_fork))!=1:raise ValueError('Different fork physics')
                digest=at_fork[0]
                before=[im for step,im in frames if step in (t-8,t-4,t)]
        commands=[]
        for j in active:
            arm=arms[j]
            if t==arm['next']:
                if j==1 and common and (base is None or t<base+6):
                    plan=arms[0]['plan'].copy()
                else:
                    plan=plan_at(worker,obs[j],key,len(arm['cuts']))
                arm['cuts'].append(t);arm['plan']=plan
                if j==0 and base is None and t%16==0 and t>=16:
                    index=has_transition(plan,arm['previous'])
                    if index>=0 or t==96:
                        base=t;transition=index;reason='predicted transition' if index>=0 else 'deadline'
                        first_plan=plan.copy()
                duration=8
                if base is not None:
                    if t==base:duration=(6,10)[j]
                    elif t==base+(6,10)[j]:duration=(10,6)[j]
                arm['next']=t+duration
            a=arm['plan'][t-arm['cuts'][-1]].copy()
            commands.append(a);arm['actions'].append(a);arm['previous']=a
        if common and (base is None or t<base+6) and not np.array_equal(*commands):
            raise ValueError('Applied controls differ before fork')
        replies=list(pool.map(lambda args:sims[args[0]].step(args[1]),zip(active,commands)))
        pending=[]
        for j,reply in zip(active,replies):
            obs[j].update(reply)
            arms[j]['won']=bool(reply['success'])
            if not reply['done'] and t+1<horizon:pending.append(j)
            else:arms[j]['end']=reply['img'][::2,::2].copy()
        active=pending
    steps=np.array([len(a['actions']) for a in arms])
    won=np.array([a['won'] for a in arms])
    if not digest and (steps[0]!=steps[1] or won[0]!=won[1]):raise ValueError('Pre-fork endpoints differ')
    info=dict(**row)
    info.update(nominal_base=row['base'],base=96 if base is None else base,trigger=reason,transition_index=transition,
                proposed_plan=first_plan if first_plan is not None else np.empty((0,7),np.float32),
                obs=np.stack(history),before=np.asarray(before),terminal=np.stack([x['end'] for x in arms]),
                success=won,steps=steps,horizon=horizon,digest=digest,reset=sig[0],
                utility=won.astype(float)+.2*(1-steps/horizon),unused_wrist_differences=np.asarray(unused,np.int32).reshape(-1,3))
    for j,arm in enumerate(arms):
        cuts=np.asarray(arm['cuts'])
        for b in range(0,int(steps[j])-15,16):
            if np.count_nonzero((cuts>=b)&(cuts<b+16))!=2:raise ValueError('Query budget differs')
        info['cuts'+str(j)]=cuts;info['action'+str(j)]=np.stack(arm['actions'])
    return info


@torch.inference_mode()
def run(root,official,stage,socket):
    spec=register(root)
    if stage=='seal':return
    if stage=='test' and not (root/'heads/lock.json').exists():raise ValueError('Source heads must be locked')
    take={'train','calibration'} if stage=='source' else {'gate_heldout','motor_known_long'}
    out=root/'pairs';out.mkdir(exist_ok=True)
    assets=AnchorAssets();sims=[]
    try:
        for j in range(2):
            sims.append(Sim(port=17910+j,server=str(official/'code/sim_server.py'),log=str(root/'logs'/f'engine{j}.log')))
        with Client(socket,family='AF_UNIX') as conn, ThreadPoolExecutor(max_workers=2) as pool:
            audit=root/'query_audit'
            if stage=='source' and (audit/'inputs.json').exists() and not (audit/'model_replay.json').exists():
                from query_replay import replay
                replay(audit,conn)
            for row in spec['pairs']:
                dest=out/(row['key']+'.npz')
                if row['split'] not in take or dest.exists():continue
                data=run_pair(row,sims,conn,pool,assets)
                temp=dest.with_suffix('.part')
                with temp.open('wb') as f:np.savez_compressed(f,**data)
                temp.replace(dest)
                print(row['key'],data['base'],data['trigger'],flush=True)
            conn.send(None)
    finally:
        for sim in sims:sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('official',type=Path)
    p.add_argument('stage',choices=['seal','source','test']);p.add_argument('socket',nargs='?',default='')
    a=p.parse_args();run(a.root,a.official,a.stage,a.socket)
