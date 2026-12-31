"""Disentangle arm phase and jaw phase at a pre-identified, causal planned jaw reversal."""
from collections import deque
import numpy as np
import torch
import onpolicy_collect as runner
from collect import array_hash,clean
from native import geometry
from pixel_model import HISTORY,resize_rgb
from phase import advance

def fork(case,arm,motor,clocks,lock):
    obs=yield 'reset',case
    lang=motor.language[motor.names[clean(obs['task'])]];text=torch.as_tensor(lang,device='cuda')[None]
    hist=deque(maxlen=HISTORY);path=deque(maxlen=HISTORY);raw=deque(maxlen=HISTORY)
    fields='q prev a phase_arm phase_jaw speed_arm speed_jaw launch proposal physics front_hash wrist_hash frames front_film wrist_film'
    log={k:[]for k in fields.split()};previous=np.zeros(7,'f');pos_a=pos_j=0.;event=case['event'];reached=False;feat={}
    horizon=int(obs['max_steps'])
    for t in range(horizon+1):
        front,wrist,q=obs['img'],obs['wrist'],np.array(obs['state'],'f')
        log['q'].append(q.copy());log['front_hash'].append(array_hash(front));log['wrist_hash'].append(array_hash(wrist))
        if t<=event:log['physics'].append((yield 'fingerprint',None))
        if t%12==0 or t==event or obs.get('done') or t==horizon:
            log['frames'].append(t);log['front_film'].append(front[::4,::4].copy());log['wrist_film'].append(wrist[::4,::4].copy())
        if obs.get('done') or t==horizon:break
        f,w=resize_rgb(front),resize_rgb(wrist);qg=torch.as_tensor(q,device='cuda');pg=torch.as_tensor(previous,device='cuda')
        hist.append((*motor.embed(f,w),qg,pg));raw.append((f,w,q.copy(),previous.copy()))
        if t<=event:
            with torch.inference_mode():
                v=clocks['turn'].frame_tokens(torch.as_tensor(f,device='cuda')[None],torch.as_tensor(w,device='cuda')[None]);path.append((v[0][0],v[1][0],qg,pg))
        if t==event:
            reached=True;z=geometry(clocks['turn'],[path[0]]*(HISTORY-len(path))+list(path),text,plan,t%10)
            feat=dict(**z,held=plan.copy(),age=t%10,language=lang.copy(),**{k:np.stack(c)for k,c in zip(('front','wrist','sensor_q','sensor_prev'),zip(*raw))})
        if t%10==0:
            plan=motor.proposal(hist,text);pos_a=pos_j=0.;log['launch'].append(t);log['proposal'].append(plan.copy())
        pulse=0<=t-event<4
        da=(0. if arm=='hold' else .5 if arm in ('both_slow','arm_slow')else 1.)if pulse else 1.
        dj=(0. if arm=='hold' else .5 if arm in ('both_slow','jaw_slow')else 1.)if pulse else 1.
        action,na=advance(plan,pos_a,da,previous)
        jaw,nj=advance(plan,pos_j,dj,previous);action[6]=jaw[6]
        for k,value in dict(prev=previous.copy(),a=action.copy(),phase_arm=pos_a,phase_jaw=pos_j,speed_arm=da,speed_jaw=dj).items():log[k].append(value)
        pos_a,pos_j=na,nj;previous=action.copy();obs=yield 'step',action
    truth=yield 'end_metrics',None;g=int(obs.get('success',False));clauses=np.asarray(truth['fields']['clauses'],bool);assert g==int(clauses[-1].all())
    return dict(**{k:np.asarray(v)for k,v in log.items()},**feat,**case,arm=arm,lock=lock,steps=t,goal=g,reached=reached,
        clauses=clauses,targets=np.array(truth['terminals'],int),grasp=truth['fields']['grasp'],rise=truth['fields']['rise'],end=(yield 'fingerprint',None))

if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--width',type=int,required=True);p.add_argument('--port',type=int,required=True)
    runner.fork=fork;runner.main(p.parse_args())
