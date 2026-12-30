"""Collect actual counterfactual renewals from states visited by either fitted free clock."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import numpy as np
import torch
from collect import Motor,array_hash,clean,emit,execute
from pixel_model import HISTORY,MIN_AGE,MAX_AGE,PixelActor,resize_rgb
from sim_client import Sim


@torch.inference_mode()
def observer(model,frames,qs,ps,language,held,age):
    z=model.encode_tokens(*frames,qs,ps,language)
    if held is None or not MIN_AGE<=age<MAX_AGE:return None
    index=torch.tensor([[HISTORY-1]],device='cuda')
    return float(model.logit(z,index,torch.full_like(index,age),held[None])[0,0]-model.threshold)


def fork(case,arm,motor,clocks,lock):
    obs=yield 'reset',case
    title=obs['task'];language=motor.language[motor.names[clean(title)]];text=torch.from_numpy(language)[None].cuda()
    horizon=int(obs['max_steps']);prev=np.zeros(7,'f');origin=None;held=None;at=None;later=None;reason='not_reached'
    source_origin=-1;base=case['donor']
    records='a prev q launch proposal direct turn age front_hash wrist_hash physics frames front_film wrist_film'
    d={k:[] for k in records.split()};bank=deque(maxlen=HISTORY);actual=deque(maxlen=HISTORY)
    sensor={}
    for tick in range(horizon+1):
        img,wrist=obs['img'],obs['wrist'];q=np.asarray(obs['state'],dtype='f')
        d['front_hash'].append(array_hash(img));d['wrist_hash'].append(array_hash(wrist));d['q'].append(q.copy())
        if at is None or tick<=at:d['physics'].append((yield 'fingerprint',None))
        def photo():
            if not d['frames'] or d['frames'][-1]!=tick:
                d['frames'].append(tick);d['front_film'].append(img[::4,::4].copy());d['wrist_film'].append(wrist[::4,::4].copy())
        if tick%12==0 or obs.get('done') or tick==horizon:photo()
        if obs.get('done') or tick==horizon:break
        rgb=[resize_rgb(x) for x in (img,wrist)]
        actual.append((*rgb,q.copy(),prev.copy()))
        with torch.inference_mode():
            images=[torch.as_tensor(x,device='cuda')[None] for x in rgb]
            zs=[]
            for mod in (motor.actor,clocks['direct'],clocks['turn']):
                zs.extend([t[0] for t in mod.frame_tokens(*images)])
            bank.append((*zs,torch.from_numpy(q).cuda(),torch.from_numpy(prev).cuda()))
            history=[bank[0]]*(HISTORY-len(bank))+list(bank);features=[torch.stack(x)[None]for x in zip(*history)]
            qs,ps=features[-2:]
            age=0 if origin is None else tick-origin
            scores={k:observer(clocks[k],features[j:j+2],qs,ps,text,held,age) for k,j in (('direct',2),('turn',4))}
            if at is None and tick>=case['seek_from'] and 3<=age<=17:
                native=scores[base];alternate=scores['turn' if base=='direct' else 'direct']
                gates={'near_threshold':abs(native)<=.60,'own_refresh':native>0,'policy_disagreement':(native>0)!=(alternate>0)}
                if gates[case['stratum']] or tick>=case['seek_from']+case['fallback_after']:
                    at=tick;source_origin=origin;later=tick+min(case['defer'],20-age)
                    reason=case['stratum'] if gates[case['stratum']] else 'fallback'
                    prev_obs=[actual[0]]*(HISTORY-len(actual))+list(actual)
                    for k,x in zip(('front','wrist','sensor_q','sensor_prev'),zip(*prev_obs)):sensor[k]=np.stack(x)
                    sensor.update(language=language,held=held.cpu().numpy().copy(),age=age);photo()
            if at is not None and at<=tick<later+3:launch=tick==(at if arm=='now' else later)
            else:launch=origin is None or age>=20 or (scores[base] is not None and scores[base]>0)
            if launch:
                assert origin is None or 3<=age<=20
                mixed=motor.actor.encode_tokens(*features[:2],qs,ps,text)
                held=motor.actor.native(motor.actor.forecasts(mixed[:,-1]))[0]
                origin=tick;d['launch'].append(tick);d['proposal'].append(held.cpu().numpy().copy())
            assert 0<=tick-origin<20
            action=held[tick-origin].cpu().numpy().copy()
        for k in scores:d[k].append(np.nan if scores[k] is None else scores[k])
        d['age'].append(age);d['a'].append(action.copy());d['prev'].append(prev);prev=action
        obs=yield 'step',action
    end=yield 'fingerprint',None;g=yield 'end_metrics',None
    goal=int(obs.get('success',False));clauses=np.asarray(g['fields']['clauses'],bool);assert goal==int(clauses[-1].all())
    # Native pre-query age trajectory takes a distinct key from single decision age.
    d['pre_age']=d.pop('age')
    return dict(**{k:np.asarray(v) for k,v in d.items()},**sensor,id=case['id'],scene=case['scene'],suite=case['suite'],task=case['task'],
        layout=case['layout'],donor=base,stratum=case['stratum'],arm=arm,fork=-1 if at is None else at,delay=-1 if later is None else later,
        origin=source_origin,reason=reason,goal=goal,steps=tick,horizon=horizon,task_name=title,clauses=clauses,
        grasp=np.asarray(g['fields']['grasp']),rise=np.asarray(g['fields']['rise']),end_physics=end,lock=lock)


def main(a):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    config=json.loads(sys.stdin.buffer.readline());clocks={}
    for mode in ('direct','turn'):
        size=struct.unpack('>Q',sys.stdin.buffer.read(8))[0];raw=sys.stdin.buffer.read(size)
        assert hashlib.sha256(raw).hexdigest()==config['weights'][mode]
        state=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        model=PixelActor(mode).cuda().eval();model.load_state_dict(state['state']);clocks[mode]=model
    motor=Motor(a.parent,a.inputs)
    iterator=iter(config['jobs']);envs=[]
    def start():
        job=next(iterator,None)
        if job is None:return None
        c=job['case'];arm=job['arm'];sim=fork(c,arm,motor,clocks,config['lock'])
        return c,arm,sim,next(sim)
    try:
        with ThreadPoolExecutor(max_workers=a.width) as pool:
            envs=list(pool.map(lambda i:Sim(a.port+i,server=str(a.inputs/'server.py'),log='/dev/null'),range(a.width)))
            active=[start() for e in envs]
            while any(active):
                ix=[i for i,v in enumerate(active) if v is not None]
                responses=list(pool.map(lambda i:execute(envs[i],*active[i][3]),ix))
                for i,obs in zip(ix,responses):
                    c,arm,sim,_=active[i]
                    try:active[i]=(c,arm,sim,sim.send(obs))
                    except StopIteration as end:
                        emit('branches/'+c['id']+'_'+arm+'.npz',end.value);active[i]=start()
    finally:
        for env in envs:
            try:env.close()
            except (TimeoutError,ConnectionError,BrokenPipeError):pass

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--width',type=int,default=4);p.add_argument('--port',type=int,default=27840);main(p.parse_args())
