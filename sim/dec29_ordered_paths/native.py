"""Causal camera-route policy replay with physically matched reference programs and recorded controls."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
import torch
from protocol import ARMS,LENGTH,PHASE,sha
from extension import EXTRA
from capture import record,start,rgb,digest,send,receive
from actor import Actor

GAINS=(0.,.18,.30,.48)
LEARNED=['fixed_direct','ordered_direct','ordered_geometry']
VAL_ARMS=[f'{a}@{g:.2f}'for a in LEARNED for g in GAINS]

def measured_cmd(q,route,t):
    z=route[min(t+2,LENGTH)];cmd=np.zeros(7,'f');cmd[:3]=np.clip(59*(z[:3]-q[:3]),-.85,.85)
    # The ceiling alone can see the measured jaw opening on the recorded demonstration.
    j=abs(z[6]-z[7]);cmd[6]=1 if j<.050 else -1
    return cmd

def run(args):
    from sim_client import Sim
    root=args.root;spec=json.loads((root/'protocol.json').read_text());select=json.loads((root/'selection.json').read_text()) if args.split=='test' else None
    run_lock=json.loads((root/'launch.json').read_text());assert all(sha(root/k)==v for k,v in run_lock['files'].items())
    if select:
        assert select['fit']==sha(root/'fit.json') and select['protocol']==sha(root/'protocol.json') and select['interventions']==sha(root/'interventions.json')
    fit=json.loads((root/'fit.json').read_text());assert all(sha(root/k)==v for k,v in fit['files'].items())
    model=Actor(root);methods=VAL_ARMS if args.split=='validation' else [*ARMS,*EXTRA]
    env=Sim(port=args.port,server=args.server,log=str(root/f'sim_{args.port}.log'))
    try:
        for i,r in enumerate([c for c in spec['cases'] if c['split']==args.split]):
            if i%2!=args.shard or r['key'] in args.skip.split(','):continue
            refs=[record(env,r,j)for j in range(2)]
            if refs[0]['start']!=refs[1]['start']:raise ValueError('reference start mismatch '+r['key'])
            pictures=np.stack([b['rgb']for b in refs]);inputs=pictures.copy();inputs[1,-1]=inputs[0,-1]
            codes=[model.visual(inputs[j,0],inputs[j])for j in range(2)]
            results={k:[] for k in ('q','actions','requested','rgb','done','end','query_camera_sha')};shared={};checks=0
            for order in (0,1):
                horizon={k:[]for k in results}
                for arm in methods:
                    mode=arm.split('@')[0];gain=float(arm.split('@')[-1]) if '@'in arm else float(select['gain'])
                    o,fp=start(env,r)
                    if fp!=refs[order]['start']:raise ValueError('controller started elsewhere '+r['key']+arm)
                    learned=mode not in ('measured_reference','hold','demonstration')
                    if learned:
                        model.gain=gain;donor=codes[1-order] if mode in ('geometry_swapped','geometry_swapped_area') else None
                        model.prepare(mode,o['state'],inputs[order],codes[order],donor)
                    frames=[rgb(o['img'])];qs=[o['state']];commands=[];req=[];flags=[];digests=[digest(frames[0])];h=hashlib.sha256(b'initial')
                    for t in range(LENGTH):
                        if learned:requested=model.step(t,frames[-1],o['state'])
                        elif mode=='measured_reference':requested=measured_cmd(o['state'],refs[order]['q'],t)
                        elif mode=='demonstration':requested=refs[order]['a'][t]
                        else:requested=np.array([0,0,0,0,0,0,-1],'f')
                        a=requested.copy()
                        if 'impulse' in mode and 17<=t<=19:a[:2]=np.clip(a[:2]+np.array([.48,-.22],'f'),-1,1)
                        if learned:model.applied(a)
                        o=env.step(a);im=rgb(o['img']);framehash=digest(im)
                        commands.append(a);req.append(requested);qs.append(o['state']);flags.append(o['done']);frames.append(im);digests.append(framehash)
                        h.update(np.ascontiguousarray(a,'f').tobytes());key=h.digest();stamp=(framehash,digest(o['state']))
                        if key in shared:
                            checks+=1
                            if shared[key]!=stamp:raise ValueError(f'Shared native commands diverged {r["key"]} {arm} {t}')
                        else:shared[key]=stamp
                    terminal=env.fingerprint()
                    if mode=='demonstration':
                        assert terminal==refs[order]['end'] and np.array_equal(qs,refs[order]['q']) and np.array_equal(frames,refs[order]['rgb']),('demonstration did not replay',r['key'])
                    for k,v in zip(horizon,(qs,commands,req,frames if args.split=='test' else [],flags,terminal,digests)):horizon[k].append(v)
                for k,v in horizon.items():results[k].append(v)
            if args.split=='test':
                for order in (0,1):
                    j=methods.index('geometry_swapped');other=methods.index('ordered_geometry')
                    assert np.array_equal(results['actions'][order][j],results['actions'][1-order][other]) and np.array_equal(results['q'][order][j],results['q'][1-order][other]),('opposite prompt intervention consistency',r['key'])
                a=methods.index('geometry_endpoint');assert np.array_equal(results['actions'][0][a],results['actions'][1][a]),'Endpoint-only exposed goal order'
            packet={k:np.asarray(v) for k,v in results.items()};packet.update(methods=methods,shared_prefix_checks=checks,launch=sha(root/'launch.json'),fit=sha(root/'fit.json'),selection=sha(root/'selection.json') if select else '',goal_rgb=pictures,goal_q=np.stack([b['q']for b in refs]),goal_a=np.stack([b['a']for b in refs]),goal_end=[b['end']for b in refs],start=refs[0]['start'])
            send(r['key'],packet)
    finally:env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','receive']);p.add_argument('root',type=Path);p.add_argument('--split',choices=['validation','test']);p.add_argument('--server');p.add_argument('--port',type=int);p.add_argument('--shard',type=int,default=0);p.add_argument('--skip',default='');a=p.parse_args();torch.set_num_threads(1);(receive(a.root)if a.mode=='receive' else run(a))
