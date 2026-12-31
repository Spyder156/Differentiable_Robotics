"""Observe a mature frozen robot and execute one of six care interventions from the same prefix."""
from collections import deque
import sys
import numpy as np
import torch
import torch.nn.functional as F
import onpolicy_collect as runner
from collect import array_hash,clean
from pixel_model import HISTORY,resize_rgb
from phase import advance


@torch.inference_mode()
def geometry(clock,history,text,proposal,age):
    cols=[torch.stack(col)[None]for col in zip(*history)]
    h=clock.encode_tokens(*cols,text)
    idx=torch.as_tensor([[HISTORY-1]],device=text.device)
    saved={}
    def points(_,x,y):saved['p']=(x[0][...,:y.shape[-1]]+y)[0,0].float()
    def axis(_,x,y):saved['d']=F.normalize(y[0,0].float(),dim=-1)
    hooks=[clock.path.register_forward_hook(points),clock.direction.register_forward_hook(axis)]
    try:u=clock.logit(h,idx,torch.full_like(idx,age),torch.as_tensor(proposal,device=text.device)[None])
    finally:
        for hook in hooks:hook.remove()
    p=saved['p'];v=F.normalize(p[2]-p[1],dim=-1,eps=1e-5)-F.normalize(p[1]-p[0],dim=-1,eps=1e-5)
    signed=float(v@saved['d'])
    return dict(path=p.cpu().numpy(),delta=v.cpu().numpy(),axis=saved['d'].cpu().numpy(),
                mixed=h[0,-1].cpu().numpy(),bend=float(v.norm()),signed=signed,margin=float(u.item()-clock.threshold))


def fork(case,arm,motor,clocks,lock):
    obs=yield 'reset',case
    text=motor.language[motor.names[clean(obs['task'])]];language=torch.as_tensor(text,device='cuda')[None]
    title=obs['task'];horizon=obs['max_steps'];before=deque(maxlen=HISTORY);seen=deque(maxlen=HISTORY);clockhist=deque(maxlen=HISTORY)
    previous=np.zeros(7,'f');plan=None;origin=0;phase=0.;at=-1;reason='unreached';features={};bends=[]
    fields='a prev q launch proposal phase advance forced_hold front_hash wrist_hash physics frames front_film wrist_film'
    d={k:[]for k in fields.split()}
    for tick in range(horizon+1):
        front,wrist,q=obs['img'],obs['wrist'],np.asarray(obs['state'],'f')
        d['q'].append(q.copy());d['front_hash'].append(array_hash(front));d['wrist_hash'].append(array_hash(wrist))
        if at<0:d['physics'].append((yield 'fingerprint',None))
        if tick%12==0 or obs.get('done') or tick==horizon:
            d['frames'].append(tick);d['front_film'].append(front[::4,::4].copy());d['wrist_film'].append(wrist[::4,::4].copy())
        if obs.get('done') or tick==horizon:break
        f,w=resize_rgb(front),resize_rgb(wrist)
        qg=torch.as_tensor(q,device='cuda');ag=torch.as_tensor(previous,device='cuda')
        mt=motor.embed(f,w);before.append((*mt,qg,ag));seen.append((f,w,q.copy(),previous.copy()))
        age=tick-origin
        if at<0:
            with torch.inference_mode():
                vt=clocks['turn'].frame_tokens(torch.as_tensor(f,device='cuda')[None],torch.as_tensor(w,device='cuda')[None])
                clockhist.append((vt[0][0],vt[1][0],qg,ag))
                if plan is not None and 3<=age<=5:
                    pose=geometry(clocks['turn'],[clockhist[0]]*(HISTORY-len(clockhist))+list(clockhist),language,plan,age)
                    rank=float((np.count_nonzero(np.asarray(bends)<=pose['bend'])+.5)/(len(bends)+1))
                    eligible=tick>=case['seek'] and len(bends)>=6
                    match={'uniform':True,'quiet':rank<=.25,'sharp':rank>=.75}[case['stratum']]
                    if eligible and (match or tick>=case['seek']+40):
                        at=tick;reason='requested'if match else 'fallback'
                        raw=[seen[0]]*(HISTORY-len(seen))+list(seen)
                        features=dict(**pose,held=plan.copy(),age=age,fork_phase=phase,language=text.copy(),rank=rank,
                           **{k:np.stack(col)for k,col in zip(('front','wrist','sensor_q','sensor_prev'),zip(*raw))})
                    bends.append(pose['bend'])
        since=tick-at if at>=0 else -1
        extra=(arm=='refresh_now' and since==0) or (arm in ('hold_refresh','normal_refresh') and since==4)
        if tick%10==0 or extra:
            plan=motor.proposal(before,language);origin=tick;phase=0.;d['launch'].append(tick);d['proposal'].append(plan.copy())
        hold=arm in ('hold','hold_refresh') and 0<=since<4
        speed=0. if hold else .5 if arm=='slow' and 0<=since<4 else 1.
        action,next_phase=advance(plan,phase,speed,previous)
        d['phase'].append(phase);d['advance'].append(speed);d['forced_hold'].append(hold)
        d['a'].append(action.copy());d['prev'].append(previous.copy())
        phase=next_phase;previous=action.copy();obs=yield 'step',action
    metrics=yield 'end_metrics',None
    terminal=np.asarray(metrics['fields']['clauses'],bool);success=int(obs.get('success',False));assert success==terminal[-1].all()
    return dict(**{k:np.asarray(x)for k,x in d.items()},**features,**case,arm=arm,lock=lock,fork=at,reason=reason,
       task_name=title,steps=tick,horizon=horizon,goal=success,clauses=terminal,targets=np.array(metrics['terminals'],int),
       grasp=metrics['fields']['grasp'],rise=metrics['fields']['rise'],end=(yield 'fingerprint',None))


if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--width',type=int,required=True);p.add_argument('--port',type=int,required=True);runner.fork=fork;runner.main(p.parse_args())
