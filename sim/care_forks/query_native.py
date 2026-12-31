"""Hold the motor fixed while crossing fractional progress with the next actual requery time."""
from collections import deque
import argparse
from pathlib import Path
import numpy as np
import torch
import onpolicy_collect as runner
from collect import array_hash,clean
from native import geometry
from phase import advance
from pixel_model import HISTORY,resize_rgb

def fork(case,arm,motor,clocks,lock):
    obs=yield 'reset',case;tmax=obs['max_steps'];lang=motor.language[motor.names[clean(obs['task'])]];text=torch.as_tensor(lang,device='cuda')[None]
    hist=deque(maxlen=HISTORY);past=deque(maxlen=HISTORY);raw=deque(maxlen=HISTORY);last=np.zeros(7,'f')
    plan=None;phase=0.;event=-1;due=-1;slow=arm.startswith('slow');late=arm.endswith('late')
    fields='front_hash wrist_hash physics q prev a phase speed launch proposal frames front_film wrist_film';log={k:[]for k in fields.split()};sens={}
    for t in range(tmax+1):
        front,wrist,q=obs['img'],obs['wrist'],np.array(obs['state'],'f')
        log['front_hash'].append(array_hash(front));log['wrist_hash'].append(array_hash(wrist));log['q'].append(q.copy())
        if event<0:log['physics'].append((yield 'fingerprint',None))
        if t%12==0 or obs.get('done') or t==tmax:
            log['frames'].append(t);log['front_film'].append(front[::4,::4].copy());log['wrist_film'].append(wrist[::4,::4].copy())
        if obs.get('done')or t==tmax:break
        f,w=resize_rgb(front),resize_rgb(wrist);qg=torch.as_tensor(q,device='cuda');ag=torch.as_tensor(last,device='cuda')
        hist.append((*motor.embed(f,w),qg,ag))
        if event<0:
            raw.append((f,w,q.copy(),last.copy()))
            with torch.inference_mode():
                vt=clocks['turn'].frame_tokens(torch.as_tensor(f,device='cuda')[None],torch.as_tensor(w,device='cuda')[None]);past.append((vt[0][0],vt[1][0],qg,ag))
            if t>=case['seek']and 3<=t%10<=5:
                event=t;due=t-t%10+10;g=geometry(clocks['turn'],list(past),text,plan,t%10)
                sens=dict(**g,held=plan.copy(),language=lang.copy(),age=t%10,**{k:np.stack(v)for k,v in zip(('front','wrist','sensor_q','sensor_prev'),zip(*raw))})
        pay=(t%10==0 and not(late and t==due))or(late and due>=0 and t==due+2)
        if pay:
            plan=motor.proposal(hist,text);phase=0.;log['launch'].append(t);log['proposal'].append(plan.copy())
        scale=.5 if slow and event>=0 and 0<=t-event<4 else 1.
        a,nxt=advance(plan,phase,scale,last);log['phase'].append(phase);log['speed'].append(scale);log['prev'].append(last.copy());log['a'].append(a.copy())
        phase=nxt;last=a.copy();obs=yield 'step',a
    m=yield 'end_metrics',None;clauses=np.asarray(m['fields']['clauses'],bool);goal=int(obs.get('success',False));assert goal==int(clauses[-1].all())
    return dict(**{k:np.asarray(v)for k,v in log.items()},**sens,**case,arm=arm,lock=lock,fork=event,due=due,steps=t,goal=goal,clauses=clauses,
       targets=np.array(m['terminals'],int),grasp=m['fields']['grasp'],rise=m['fields']['rise'],end=(yield 'fingerprint',None))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--width',type=int,required=True);p.add_argument('--port',type=int,required=True);runner.fork=fork;runner.main(p.parse_args())
