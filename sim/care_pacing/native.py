"""Fixed motor with separately controllable launch time and within-plan phase."""
import argparse
from collections import deque
from pathlib import Path
import numpy as np
import torch
import onpolicy_collect as runner
from collect import array_hash,clean
from pixel_model import HISTORY,resize_rgb
from care_observer import geometry
from phase import advance
from policy import RatePolicy,SPEEDS,input_vector

HEADS={}


def observe(model, front, wrist):
    with torch.inference_mode():
        images=[torch.as_tensor(x,device='cuda')[None] for x in (front,wrist)]
        return [v[0] for v in model.frame_tokens(*images)]


def rollout(case,arm,motor,clocks,lock):
    obs=yield 'reset',case
    initial=yield 'fingerprint',None
    horizon=int(obs['max_steps']);title=obs['task'];text=motor.language[motor.names[clean(title)]]
    lang=torch.as_tensor(text,device='cuda')[None]
    held=None;origin=0;phase=0.;prev=np.zeros(7,'f');remaining=0;speed=1.
    bank=deque(maxlen=HISTORY);history=deque(maxlen=HISTORY)
    timer,mode=arm.split('-',1)
    d={k:[] for k in ('q prev a launch proposal phase advance offer score utility choice bend '
                       'front_hash wrist_hash frames front_film wrist_film').split()}
    for tick in range(horizon+1):
        img,hand=obs['img'],obs['wrist'];q=np.asarray(obs['state'],'f')
        d['q'].append(q.copy());d['front_hash'].append(array_hash(img));d['wrist_hash'].append(array_hash(hand))
        if tick%8==0 or obs.get('done') or tick==horizon:
            d['frames'].append(tick);d['front_film'].append(img[::4,::4].copy());d['wrist_film'].append(hand[::4,::4].copy())
        if obs.get('done') or tick==horizon: break
        f,w=resize_rgb(img),resize_rgb(hand)
        qg=torch.as_tensor(q,device='cuda');ag=torch.as_tensor(prev,device='cuda')
        bank.append((*motor.embed(f,w),qg,ag))
        history.append((*observe(clocks['turn'],f,w),qg,ag))
        age=tick-origin; pos=tick%20
        # Causal cadence has an identical two-charge budget on every completed 20 controls.
        choice_time=(timer=='geom' and 5<=pos<=15 and origin==tick-pos)
        # Intervention available once per held plan. Candidate ages are cycled independently of the scene.
        offer=held is not None and age==3+((len(d['launch'])-1)%3)
        pose=None
        if choice_time or offer:
            obs_history=[history[0]]*(HISTORY-len(history))+list(history)
            pose=geometry(clocks['turn'],obs_history,lang,held,age)
        launch=(pos==0 or (timer=='fixed' and pos==10) or
                (choice_time and (pos==15 or pose['margin']>0)))
        if launch:
            held=motor.proposal(bank,lang);origin=tick;phase=0.;remaining=0;speed=1.
            d['launch'].append(tick);d['proposal'].append(held.copy())
        selected=-1;utility=np.full(3,np.nan,'f')
        if offer and not launch:
            if mode in HEADS:
                inputs=input_vector(pose,q,prev,held,age)
                selected,utility=HEADS[mode].predict(inputs)
            elif mode in ('slow','hold','normal'):
                selected={'normal':0,'slow':1,'hold':2}[mode]
            else: raise ValueError(mode)
            remaining=4;speed=float(SPEEDS[selected])
        actual=speed if remaining else 1.
        action,next_phase=advance(held,phase,actual,prev)
        for k,v in [('a',action.copy()),('prev',prev.copy()),('phase',phase),('advance',actual),
                    ('offer',offer and not launch),('score',pose['margin'] if pose else np.nan),
                    ('bend',pose['bend'] if pose else np.nan),('choice',selected),('utility',utility)]:
            d[k].append(v)
        if remaining: remaining-=1
        phase=next_phase;prev=action.copy();obs=yield 'step',action
    end=yield 'fingerprint',None;g=yield 'end_metrics',None
    goal=int(obs.get('success',False));clauses=np.asarray(g['fields']['clauses'],bool)
    assert goal==clauses[-1].all()
    launch=np.asarray(d['launch'])
    for b in range(tick//20):
        assert sum((launch>=20*b)&(launch<20*b+20))==2
    return dict(**{k:np.asarray(v) for k,v in d.items()},**case,arm=arm,goal=goal,steps=tick,
                horizon=horizon,title=title,initial=initial,end=end,clauses=clauses,
                grasp=g['fields']['grasp'],rise=g['fields']['rise'],targets=np.asarray(g['terminals'],int),lock=lock)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--port',type=int,required=True);p.add_argument('--width',type=int,required=True)
    p.add_argument('--heads',type=Path)
    a=p.parse_args()
    if a.heads: HEADS.update({tag:RatePolicy(v) for tag,v in torch.load(a.heads,map_location='cpu',weights_only=True).items()})
    runner.fork=rollout;runner.main(a)
