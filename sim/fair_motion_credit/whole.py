"""Run prospectively selected return clocks with repeated closed-loop decisions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import numpy as np
import torch
from collect import Motor,array_hash,clean,emit,execute
from pixel_model import PixelActor,PixelPolicy
from runtime import ReturnPolicy
from sim_client import Sim


def trials(obs,case,motor,clock,language,recipe,pattern,tag,cfg):
    p=PixelPolicy(motor,'cuda') if clock is None else ReturnPolicy(motor,clock,recipe,capture=True)
    start=[(yield 'fingerprint',None),array_hash(obs['img']),array_hash(obs['wrist']),array_hash(obs['state'])]
    instruction=obs['task'];prev=np.zeros(7,'f');lang=language[clean(instruction)];next_tick=0
    d={k:[] for k in ('a','prev','q','front_hash','wrist_hash','launch','proposal','pre_age','age','utility','state','candidate_ticks','candidate_points','candidate_axis','candidate_replay','frames','front','wrist')}
    limits=int(obs['max_steps'])
    for t in range(limits):
        args=obs['img'],obs['wrist'],obs['state'],prev,lang,t
        action,info=p.step(*args,force_start=t==next_tick if pattern is not None else None)
        if info.get('surface'):
            surf=info['surface'];d['candidate_ticks'].append(t);d['candidate_points'].append(surf['points'])
            d['candidate_axis'].append(surf['axis']);d['candidate_replay'].append(surf['replay'])
        if info['start']:
            d['launch'].append(t);d['proposal'].append(info['plan'].copy())
            if pattern is not None:next_tick=t+pattern[(len(d['launch'])-1)%len(pattern)]
        assert np.array_equal(action,d['proposal'][-1][t-d['launch'][-1]])
        if t%8==0:
            d['frames'].append(t);d['front'].append(obs['img'][::4,::4].copy());d['wrist'].append(obs['wrist'][::4,::4].copy())
        d['q'].append(obs['state'].copy());d['prev'].append(prev);d['a'].append(action.copy())
        d['front_hash'].append(array_hash(obs['img']));d['wrist_hash'].append(array_hash(obs['wrist']))
        d['pre_age'].append(info['pre_age']);d['age'].append(info['age']);d['utility'].append(np.nan if info['utility'] is None else info['utility'])
        d['state'].append(info['state'].astype('f2'))
        obs=yield 'step',action
        prev=action.copy()
        if obs.get('done'):break
    n=t+1
    d['frames'].append(n);d['front'].append(obs['img'][::4,::4].copy());d['wrist'].append(obs['wrist'][::4,::4].copy())
    end=[(yield 'fingerprint',None),array_hash(obs['img']),array_hash(obs['wrist']),array_hash(obs['state'])]
    g=yield 'end_metrics',None
    goal=int(obs.get('success',False));assert goal==int(np.asarray(g['fields']['clauses'])[-1].all())
    return dict(**{k:np.asarray(v) for k,v in d.items()},**g['fields'],task_name=instruction,**case,study=tag,
                start=np.asarray(start),end=np.asarray(end),goals=json.dumps(g['goals']),objects=np.asarray(g['objects'],str),
                terminals=np.asarray(g['terminals'],int),success=goal,steps=n,issued=len(d['launch']),
                threshold=float(clock.threshold) if clock is not None else 0,lock=cfg['lock'],duration_donor=json.dumps(pattern))


def run(a):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    cfg=json.loads(sys.stdin.buffer.readline())
    weights={}
    for name,h in cfg['models'].items():
        n=struct.unpack('>Q',sys.stdin.buffer.read(8))[0];data=sys.stdin.buffer.read(n)
        assert hashlib.sha256(data).hexdigest()==h
        c=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
        m=PixelActor(c['mode']).cuda().eval();m.load_state_dict(c['state'])
        weights[name]=(m,c['recipe'])
    parent=Motor(a.parent,a.inputs);language={k:parent.language[v] for k,v in parent.names.items()}
    envs=[];iterator=iter(cfg['jobs'])
    def begin(env):
        job=next(iterator,None)
        if job is None:return None
        return (job,None,('reset',dict(suite=job['case']['suite'],task=job['case']['task'],layout=job['case']['init'])))
    try:
        with ThreadPoolExecutor(max_workers=a.width) as pool:
            envs=list(pool.map(lambda i:Sim(a.port+i,server=str(a.inputs/'server.py'),log='/dev/null'),range(a.width)))
            active=[begin(env) for env in envs]
            while any(active):
                indexes=[i for i,v in enumerate(active)if v is not None]
                replies=list(pool.map(lambda i:execute(envs[i],*active[i][2]),indexes))
                for i,obs in zip(indexes,replies):
                    job,gen,_=active[i]
                    try:
                        if gen is None:
                            ck,recipe=weights.get(job['model'],(None,'fixed'))
                            gen=trials(obs,job['case'],parent.actor,ck,language,recipe,job['donor'],job['tag'],cfg)
                            op=next(gen)
                        else:op=gen.send(obs)
                        active[i]=(job,gen,op)
                    except StopIteration as end:
                        emit(job['tag']+'/'+job['case']['id']+'.npz',end.value);active[i]=begin(envs[i])
    finally:
        for env in envs:
            try:env.close()
            except (ConnectionError,TimeoutError,BrokenPipeError):pass

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--width',type=int,default=4);p.add_argument('--port',type=int,default=27840);run(p.parse_args())
