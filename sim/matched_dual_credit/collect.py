"""Exercise both timings from each native reset; stream compact records directly to HDD."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
import hashlib
import io
import json
import os
import sys
import time

WIRE=os.fdopen(os.dup(1),'wb',buffering=0)
os.dup2(2,1)
import numpy as np
import torch
from native_dual import Sensor
from sim_client import Sim
from model import ActorPolicy
from protocol import sha


def hashed(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def export(name,d):
    file=io.BytesIO();np.savez_compressed(file,**d);payload=file.getbuffer();s=hashlib.sha256(payload).hexdigest()
    WIRE.write((json.dumps(dict(name=name,sha=s,size=len(payload)))+'\n').encode());WIRE.write(payload)
    assert sys.stdin.buffer.readline().strip().decode()==s


def check_budget(launch,plans,a):
    launches=np.asarray(launch);n=len(a)
    assert np.array_equal(a,np.asarray(plans)[np.searchsorted(launches,np.arange(n),side='right')-1,np.arange(n)-launches[np.searchsorted(launches,np.arange(n),side='right')-1]])
    for start in range(0,n,20):
        at=launches[(launches>=start)&(launches<start+20)]-start
        assert at[0]==0 and len(at)<=2 and (len(at)<2 or 5<=at[1]<=15)
        if n-start>=16:assert len(at)==2


def run_case(env,case,arm,parent,device,weights,protocol,camera_stride=0):
    obs=yield ('reset',case)
    instruction=obs['task'];horizon=int(obs['max_steps']);lang=device.language[device.ids[device.clean(obs['task'])]].detach().cpu().numpy()
    actor=ActorPolicy(parent,'cuda');prev=np.zeros(7,'f');hist=deque(maxlen=12)
    trace={k:[] for k in ('a','launch','proposal','physics','front_hash','wrist_hash','q_hash')}
    fork=None;block=None;stage=None;cause='';snapshot={}
    if camera_stride:
        trace.update(film_ticks=[],film_front=[],film_wrist=[])
    for t in range(horizon+1):
        if camera_stride and (t%camera_stride==0 or t==fork or obs.get('done') or t==horizon):
            trace['film_ticks'].append(t)
            trace['film_front'].append(obs['img'][::4,::4].copy())
            trace['film_wrist'].append(obs['wrist'][::4,::4].copy())
        for key,val in [('front_hash',obs['img']),('wrist_hash',obs['wrist']),('q_hash',obs['state'])]:trace[key].append(hashed(val))
        trace['physics'].append((yield ('fingerprint',None)))
        if obs.get('done') or t==horizon:break
        front,wrist=yield ('encode',(obs['img'],obs['wrist']))
        hist.append((front.copy(),wrist.copy(),obs['state'].copy(),prev.copy()))
        if t==fork:
            values=list(hist);values=[values[0]]*(12-len(values))+values
            snapshot={k:np.stack(x) for k,x in zip(('front','wrist','q','prev'),zip(*values))}
            snapshot.update(language=lang,plan=actor.held.detach().cpu().numpy().copy(),age=stage,tick=t)
        phase=t%20
        second=None if parent.mode!='fixed' else 10
        if block is not None and block<=t<block+20:second=stage if arm=='now' else 15
        cmd,info=actor.step(front,wrist,obs['state'],prev,lang,t,force_second=second)
        if info['start']:
            trace['launch'].append(t);trace['proposal'].append(info['proposal'])
        if block is None and phase==0 and t>=20:
            signs=info['proposal'][:15,6]>0
            change=np.flatnonzero(signs[1:]!=signs[:-1])+1
            if len(change) or t>=case['fallback_tick']:
                block=t;stage=int(np.clip(change[0],5,14)) if len(change) else case['fallback_age'];fork=t+stage
                cause='predicted_jaw_transition' if len(change) else 'scheduled_fallback'
        trace['a'].append(cmd.copy());prev=cmd.copy()
        obs=yield ('step',cmd)
    check_budget(trace['launch'],trace['proposal'],trace['a'])
    return dict(**{k:np.asarray(v) for k,v in trace.items()},**snapshot,goal=int(obs.get('success',False)),steps=t,behavior=parent.mode,
                fork=-1 if fork is None or t<=fork else fork,actor=weights,protocol=protocol,
                id=case['id'],arm=arm,instruction=instruction,cause=cause,split=case['split'],wave=case['wave'])


def batch(envs,jobs,model,sensor,weights,proto,pool,camera_stride=0):
    tasks={i:run_case(envs[i],case,arm,model,sensor,weights,proto,camera_stride) for i,(case,arm) in enumerate(jobs)}
    pending={i:next(g) for i,g in tasks.items()}
    while pending:
        i=next(iter(pending));kind=pending[i][0];ids=[i for i,v in pending.items() if v[0]==kind]
        if kind=='encode':
            front,wrist=zip(*(pending[i][1] for i in ids));a,b=sensor.encode_pair(front,wrist);obs=list(zip(a,b))
        elif kind=='reset':
            obs=list(pool.map(lambda i:envs[i].fresh_reset(*(pending[i][1][f] for f in ('suite','task','init'))),ids))
        elif kind=='step':obs=list(pool.map(lambda i:envs[i].step(pending[i][1]),ids))
        else:
            assert kind=='fingerprint'
            obs=list(pool.map(lambda i:envs[i].fingerprint(),ids))
        for i,x in zip(ids,obs):
            try:pending[i]=tasks[i].send(x)
            except StopIteration as ex:
                case,arm=jobs[i];export('branches/'+case['id']+'_'+arm+'.npz',ex.value);del pending[i]


def main(a):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.manual_seed(11)
    spec=json.loads(a.protocol.read_text());proto=sha(a.protocol)
    skip=set(json.loads(a.skip.read_text())) if a.skip else set()
    cases=[r for r in spec['rows'] if r['id'] not in skip]
    jobs=[(r,arm) for r in cases for arm in ('now','wait') if r['id']+'@'+arm not in skip]
    sensor=Sensor(a.native,'ordered')
    envs=[];pool=ThreadPoolExecutor(a.width)
    try:
        def launch(i):return Sim(a.port+i,server=str(a.native/'inputs/server.py'),log='/dev/null')
        envs=list(pool.map(launch,range(a.width)))
        print('source sensors and physical lanes ready',file=sys.stderr,flush=True)
        while not a.weights.is_file():time.sleep(1)
        model=ActorPolicy.load(a.weights,'cuda').model
        weights=sha(a.weights)
        for i in range(0,len(jobs),a.width):
            batch(envs,jobs[i:i+a.width],model,sensor,weights,proto,pool,a.camera_stride)
    finally:
        list(pool.map(lambda e:e.close(),envs));pool.shutdown()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--native',type=Path,default=Path('/tmp/aktok_matched_dual_native'));p.add_argument('--protocol',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--skip',type=Path);p.add_argument('--camera-stride',type=int,default=0);p.add_argument('--port',type=int,default=27740);p.add_argument('--width',type=int,default=4);main(p.parse_args())
