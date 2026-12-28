"""Select bandwidth from six causal observations before exactly one native ACT request."""
from collections import deque
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
import torch
from risk import GAINS,RiskRouter
def run(root,assets,lane,port,skip,sentinel):
    sys.path.insert(0,str(root/'code'));from runner import Motor,emit,digest,key
    from protocol import checksum
    sys.path.insert(0,str(root/'adaptive/code'));from gate import InnovationGate
    sys.path.insert(0,str(root/'inputs'));from sim_client import Sim
    u=root/'utility';spec=json.loads((u/'protocol.json').read_text());assert all(checksum(u/'code'/f)==h for f,h in spec['code'].items());assert (u/'fit.complete').exists()
    motor=Motor(root,assets);nets={};continuous={};records={}
    for seed in (11,22):
        g=InnovationGate().eval().cuda();g.load_state_dict(torch.load(root/'adaptive/models'/f'sensor_{seed}.pt',map_location='cuda',weights_only=True));continuous[seed]=g
        for mode in ('visual','sensor'):
            p=u/'models'/f'{mode}_{seed}.pt';rc=json.loads(p.with_suffix('.json').read_text());assert checksum(p)==rc['weights']and rc['protocol']==checksum(u/'protocol.json');net=RiskRouter().cuda().eval();net.load_state_dict(torch.load(p,map_location='cuda',weights_only=True));nets[seed,mode]=net;records[seed,mode]=rc
    env=Sim(port=port,server=str(root/'code/contact_server.py'),log=str(root/f'sim_utility_{port}.log'))
    try:
        cases=spec['cases'] if not sentinel else [dict(suite='spatial',task=0,init=9,seed=11)]
        for i,c in enumerate(cases):
            if i%2!=lane:continue
            seed=c['seed'];tag=key(c);ref=None;cache={};sensor=records[seed,'sensor']
            modes=spec['conditions'] if not sentinel else ['raw_reference','ema_reference']
            for mode in modes:
                name=tag+'_'+mode
                if name in skip:continue
                ob=env.fresh_reset(c['suite'],c['task'],c['init']);ident=motor.assets.task_id(ob['task']);start=[env.fingerprint(),digest(ob['img']),digest(ob['wrist']),digest(ob['state'])]
                if ref is None:ref=start
                else:assert ref==start
                actor=motor.actors[seed,'raw' if mode=='raw_reference'else 'smooth'];ema=lastx=lastq=None;old=np.zeros(7,'f');history=deque(maxlen=6);held=None;mlang=motor.lang[ident:ident+1]
                rec={k:[]for k in ['a','q','touch','left','right','height','img','rgb','frames','queries','gain','choice','estimated','used_history_gains']};rng=np.random.default_rng(int(hashlib.sha256(('utility-frequency/'+tag).encode()).hexdigest()[:16],16))
                for t in range(ob['max_steps']):
                    x=motor.feature(ob['img'],cache);q=torch.as_tensor(ob['state'],device='cuda')[None];prev=torch.as_tensor(old,device='cuda')[None];ema=x if ema is None else .25*x+.75*ema
                    if lastx is None:lastx=x;lastq=q
                    history.append((x,ema,lastx,q,lastq,prev))
                    if t%10==0:
                        h=list(history);h=[h[0]]*(6-len(h))+h;X=tuple(torch.stack(values,1)for values in zip(*h));est=np.full(len(GAINS),np.nan,'f');ci=-1
                        if mode=='raw_reference':v=1.
                        elif mode=='ema_reference':v=0.
                        elif mode=='source_best':ci=sensor['best_constant_index'];v=GAINS[ci]
                        elif mode=='frequency':ci=int(rng.choice(len(GAINS),p=sensor['source_frequency']));v=GAINS[ci]
                        elif mode=='continuous':
                            g=continuous[seed](*X,'sensor');v=float(g.mean())
                        else:
                            typ=mode.split('_')[1];rc=records[seed,typ];pred=nets[seed,typ](X,mlang,typ)[0].cpu().numpy();est=np.array(rc['global_mean'])+rc['shrink']*(pred-np.asarray(rc['mean_prediction']));ci=int(np.argmin(est));v=GAINS[ci]
                        embeds=[];vg=[]
                        for j,(raw,e,_,pose,_,previous)in enumerate(h):
                            mix=g[:,j] if mode=='continuous'else v;z=(e+mix*(raw-e)) if mode=='continuous' or v not in (0.,1.)else raw if v==1. else e
                            with torch.autocast('cuda',dtype=torch.bfloat16):zcode=actor.observe(z.half().float()[:,None],pose[:,None],previous[:,None],mlang)[0,0].float()
                            embeds.append(zcode);vg.append(float(mix.mean())if mode=='continuous' else float(v))
                        with torch.autocast('cuda',dtype=torch.bfloat16):proposal=actor.plan(torch.stack(embeds)[None])[0]
                        held=actor.native(proposal.float())[0].cpu().numpy();rec['queries'].append(t);rec['choice'].append(ci);rec['gain'].append(v);rec['estimated'].append(est);rec['used_history_gains'].append(vg)
                    a=held[t%10].copy();rec['a'].append(a);rec['q'].append(ob['state'].copy());rec['img'].append(digest(ob['img']))
                    for var in ('touch','left','right','height'):rec[var].append(ob['tactile_audit'][var])
                    if t%8==0:rec['rgb'].append(ob['img'][::2,::2].copy());rec['frames'].append(t)
                    lastx=x;lastq=q;old=a;res=env.step(a);ob.update(res)
                    if res['done']:break
                rec['rgb'].append(ob['img'][::2,::2].copy());rec['frames'].append(t+1)
                emit(name,dict(**c,**rec,condition=mode,start=start,end=env.fingerprint(),success=bool(ob['success']),steps=t+1,protocol=checksum(u/'protocol.json'),weight=records[seed,mode.split('_')[1]]['weights']if mode.startswith('utility_')else''))
    finally:env.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('assets',type=Path);p.add_argument('--lane',type=int,default=0);p.add_argument('--port',type=int,required=True);p.add_argument('--skip',default='');p.add_argument('--sentinel',action='store_true');a=p.parse_args()
    with torch.inference_mode():run(a.root,a.assets,a.lane,a.port,set(a.skip.split(',')),a.sentinel)
