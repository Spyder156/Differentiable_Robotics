"""Run true same-state earlier/deferred plan replacements and stream measured trajectories."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys

WIRE=os.fdopen(os.dup(sys.stdout.fileno()),'wb',buffering=0)
os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
import numpy as np
import torch
from sim_client import Sim
from pixel_model import PixelActor, resize_rgb, HISTORY


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def emit(key,fields):
    buf=io.BytesIO();np.savez_compressed(buf,**fields);payload=buf.getbuffer()
    h=hashlib.sha256(payload).hexdigest()
    WIRE.write((json.dumps(dict(name=key,size=len(payload),sha=h))+'\n').encode())
    WIRE.write(payload)
    if sys.stdin.buffer.readline().strip().decode()!=h:raise ConnectionError('HDD did not acknowledge the complete native recording')


def clean(x):return re.sub('[^a-z0-9 ]','',x.lower()).strip()


class Motor:
    def __init__(self,path,inputs,device='cuda'):
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['mode']=='fixed'
        self.actor=PixelActor('fixed').to(device).eval()
        self.actor.load_state_dict(ck['state']);self.device=device;self.weight=checksum(path)
        with np.load(inputs/'text_clip.npz') as d:
            self.language=((d['tokens']*d['mask'][...,None]).sum(1)/d['mask'].sum(1)[:,None]).astype('f')
        self.names={clean(v):int(k) for k,v in json.loads((inputs/'tasks.json').read_text()).items()}

    @torch.inference_mode()
    def embed(self,front,wrist):
        inp=[torch.as_tensor(x,device=self.device)[None] for x in (front,wrist)]
        return [t[0] for t in self.actor.frame_tokens(*inp)]

    @torch.inference_mode()
    def proposal(self,history,language):
        entries=[history[0]]*(HISTORY-len(history))+list(history)
        cols=[torch.stack([v[c] for v in entries])[None] for c in range(4)]
        h=self.actor.encode_tokens(*cols,language)
        return self.actor.native(self.actor.forecasts(h[:,-1]))[0].cpu().numpy().copy()


def echo(r,k):
    return {key:np.asarray(v) for key,v in r.items() if key!=k}


def divergence(held,age,proposal):
    past=held[age:age+3]
    new=proposal[:len(past)]
    return float(np.mean(np.abs(new[:,:6]-past[:,:6]))+.25*np.mean(new[:,6]!=past[:,6]))


def run(env,case,arm,motor,spec,collect_tape=False):
    obs=yield 'reset',case
    instruction=obs['task'];horizon=int(obs['max_steps']);lang=motor.language[motor.names[clean(instruction)]]
    text=torch.from_numpy(lang)[None].to(motor.device)
    raw_history=deque(maxlen=HISTORY);emb_history=deque(maxlen=HISTORY)
    origin=case['origin'];prev=np.zeros(7,np.float32);plan=None;last=None;fork=None;delay=None
    trace={k:[] for k in ('a','nominal','launch','proposal','q','prev','front_hash','wrist_hash','physics','shadow_ticks','shadow_disagreement',
                           'film_ticks','film_front','film_wrist')}
    tape_front=[];tape_wrist=[];sample={};reason='not_reached';shadow_proposal=None
    for t in range(horizon+1):
        trace['front_hash'].append(array_hash(obs['img']))
        trace['wrist_hash'].append(array_hash(obs['wrist']))
        q=np.asarray(obs['state'],dtype='f').copy();trace['q'].append(q.copy())
        if fork is None or t<=fork:trace['physics'].append((yield 'fingerprint',None))
        if t%16==0 or t in (fork,delay) or t==horizon or obs.get('done'):
            trace['film_front'].append(obs['img'][::4,::4].copy());trace['film_wrist'].append(obs['wrist'][::4,::4].copy());trace['film_ticks'].append(t)
        if obs.get('done',False) or t==horizon:break
        front,wrist=resize_rgb(obs['img']),resize_rgb(obs['wrist'])
        f,w=motor.embed(front,wrist)
        q_tensor=torch.from_numpy(q).to(motor.device);prev_tensor=torch.from_numpy(prev).to(motor.device)
        raw_history.append((front,wrist,q,prev.copy()));emb_history.append((f,w,q_tensor,prev_tensor))
        if collect_tape:tape_front.append(front);tape_wrist.append(wrist)
        age=t-origin;shadow_proposal=None
        if t>origin and fork is None:
            if case['stratum']=='uniform':
                chosen=age==case['legal_age']; trigger='hashed_age'
            else:
                chosen=False;trigger='not_reached'
                if age>=case['first_age']:
                    shadow_proposal=motor.proposal(emb_history,text)
                    delta=divergence(plan,age,shadow_proposal)
                    trace['shadow_ticks'].append(t);trace['shadow_disagreement'].append(delta)
                    chosen=delta>=.16 or age>=case['fallback_age']
                    trigger='proposal_disagreement' if delta>=.16 else 'causal_fallback'
            if chosen:
                fork=t;delay=origin+min(20,age+case['defer']);reason=trigger
                hist=[raw_history[0]]*(HISTORY-len(raw_history))+list(raw_history)
                sample={k:np.stack(x) for k,x in zip(['front','wrist','sensor_q','sensor_prev'],zip(*hist))}
                sample.update(language=lang.copy(),held=plan.copy(),age=age)
                if not trace['film_ticks'] or trace['film_ticks'][-1]!=t:
                    trace['film_front'].append(obs['img'][::4,::4].copy());trace['film_wrist'].append(obs['wrist'][::4,::4].copy());trace['film_ticks'].append(t)
        if t<=origin:launch=t%10==0
        elif fork is None:launch=False
        else:
            selected=fork if arm=='now' else delay
            launch=t==selected or (t>=delay+10 and (t-delay)%10==0)
        if launch:
            if last is not None:assert 3<=t-last<=20,(case['id'],arm,t,last)
            plan=shadow_proposal if shadow_proposal is not None else motor.proposal(emb_history,text)
            trace['launch'].append(t);trace['proposal'].append(plan);last=t
        assert plan is not None and 0<=t-last<20
        nominal=plan[t-last].copy();action=nominal.copy()
        if case['stratum']=='pulse' and origin-4<=t<origin:
            i=case['pulse_axis'];action[i]=np.clip(action[i]+case['pulse_sign']*.28,-1.,1.)
        assert np.abs(action).max()<=1 and abs(action[6])==1 and np.isfinite(action).all()
        trace['nominal'].append(nominal);trace['a'].append(action);trace['prev'].append(prev.copy());prev=action
        obs=yield 'step',action
    end=yield 'fingerprint',None
    metrics=yield 'end_metrics',None
    clauses=np.asarray(metrics['fields']['clauses'],bool)
    goal=int(obs.get('success',False));assert goal==int(clauses[-1].all())
    result={**{k:np.asarray(v) for k,v in trace.items()},**sample,clauses=clauses,grasp=np.asarray(metrics['fields']['grasp']),
            rise=np.asarray(metrics['fields']['rise']),target_indices=np.asarray(metrics['terminals'],int),
            task_name=instruction,end_physics=end,actor=motor.weight,protocol=spec,case=case['id'],scene=case['scene'],
            suite=case['suite'],task=case['task'],layout=case['layout'],stratum=case['stratum'],arm=arm,reason=reason,
            goal=goal,steps=t,horizon=horizon,fork=-1 if fork is None else fork,delay=-1 if delay is None else delay,
            fast_goal=goal*(1.-.25*t/horizon),shadow_count=len(trace['shadow_ticks']),issued_count=len(trace['launch']),
            unique_decoder_forwards=len(set(trace['shadow_ticks'])|set(trace['launch']))}
    if collect_tape:
        result.update(tape_front=np.stack(tape_front),tape_wrist=np.stack(tape_wrist),tape_language=lang)
    return result


def execute(env,operation,x):
    if operation=='step':return env.step(x)
    if operation=='reset':return env.fresh_reset(x['suite'],x['task'],x['layout'])
    if operation=='fingerprint':return env.fingerprint()
    if operation=='end_metrics':
        env._send(dict(cmd=operation));return env._recv()
    raise ValueError(operation)


def work(a):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.manual_seed(11)
    motor=Motor(a.weights,a.inputs,a.device);assert motor.weight==a.sha256
    rows=json.loads(a.roster.read_text());done=set(json.loads(a.resume.read_text()));spec=checksum(a.protocol)
    tasks=[(r,arm) for r in rows for arm in ('now','wait') if r['id']+'_'+arm not in done]
    if a.max_cases:tasks=tasks[:2*a.max_cases]
    iterator=iter(tasks)
    def start(env):
        job=next(iterator,None)
        if job is None:return None
        r,arm=job
        sim=run(env,r,arm,motor,spec,collect_tape=r['split']=='validation' and r['stratum']=='uniform' and arm=='now')
        return (r,arm,sim,next(sim))
    envs=[]
    try:
        with ThreadPoolExecutor(max_workers=a.width) as pool:
            launch=lambda i:Sim(a.port+i,server=str(a.inputs/'server.py'),log='/dev/null')
            envs=list(pool.map(launch,range(a.width)))
            print('private physical reactors ready',len(envs),'remaining',len(tasks),file=sys.stderr,flush=True)
            pending=[start(env) for env in envs]
            while any(pending):
                keys=[i for i,v in enumerate(pending) if v is not None]
                replies=list(pool.map(lambda i:execute(envs[i],*pending[i][3]),keys))
                for i,obs in zip(keys,replies):
                    r,arm,sim,_=pending[i]
                    try:pending[i]=(r,arm,sim,sim.send(obs))
                    except StopIteration as stop:
                        emit('branches/'+r['id']+'_'+arm+'.npz',stop.value);pending[i]=start(envs[i])
    finally:
        for env in envs:
            try:env.close()
            except (TimeoutError,ConnectionError,BrokenPipeError):pass


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--sha256',required=True)
    p.add_argument('--roster',type=Path,required=True);p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--resume',type=Path,required=True);p.add_argument('--inputs',type=Path,default=Path('/tmp/aktok_matched_dual_native/inputs'))
    p.add_argument('--port',type=int,default=27840);p.add_argument('--width',type=int,default=4);p.add_argument('--device',default='cuda');p.add_argument('--max-cases',type=int)
    work(p.parse_args())
